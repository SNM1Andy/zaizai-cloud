"""Cloud-representation world model: encoder, predictor, arm variants and loss functions.

A state is represented as a "cloud": a centre (mu) and a per-dimension width (variance).
A 6-layer encoder maps byte-level state text to a cloud; a 2-layer predictor maps
(cloud, action) to the predicted cloud of the next state. An EMA target encoder provides
the regression targets.

Arms:
    M   full model: residual centre, learned widths, EMA target, in-batch contrastive loss,
        hinge + covariance regularisers.
    M0  M without the contrastive term and without the temperature parameter.
    A   frozen online encoder, no target encoder, separate action embedding;
        covariance is recorded but not added to the loss.
    D   point-estimate variant: encoder has no width head, a single learned global width,
        covariance enters the loss.
"""
from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F

D_MODEL, HEADS, LATENT, VOCAB = 192, 6, 128, 260
PAD, BOS, EOS, CUT = 256, 257, 258, 259

ARMS = ('M', 'M0', 'A', 'D')
RESIDUAL_ARMS = ('M', 'A', 'D')      # predicted centre = mu + delta
CONTRASTIVE_ARMS = ('M', 'A', 'D')   # in-batch contrastive loss with one trainable temperature
COV_LOSS_ARMS = ('M', 'D')           # lambda_cov * L_cov enters the loss; A only records L_cov
TAU_INIT = 8.0
NCE_WEIGHT = 1.0
EMA_RATE = 0.004


def _pack(fields, label_from=None):
    """Concatenate fields (ints or [batch, n] tensors) and compact each row so padding sits on the right."""
    ref = next(x for x in fields if isinstance(x, torch.Tensor))
    tokens, labels = [], []
    for i, field in enumerate(fields):
        x = ref.new_full((ref.shape[0], 1), field) if isinstance(field, int) else field
        tokens.append(x)
        label = label_from is not None and i >= label_from
        labels.append(x.ne(PAD) if label else torch.zeros_like(x, dtype=torch.bool))
    ids = torch.cat(tokens, dim=1)
    valid = ids.ne(PAD)
    length = ids.shape[1]
    key = torch.arange(length, device=ids.device) + (~valid).long() * length
    order = key.argsort(dim=1)[:, :int(valid.sum(1).max().item())]
    return ids.gather(1, order), torch.cat(labels, dim=1).gather(1, order)


class _Block(nn.Module):
    def __init__(self, ffn):
        super().__init__()
        self.ln1 = nn.LayerNorm(D_MODEL)
        self.qkv = nn.Linear(D_MODEL, 3 * D_MODEL)
        self.out = nn.Linear(D_MODEL, D_MODEL)
        self.ln2 = nn.LayerNorm(D_MODEL)
        self.up = nn.Linear(D_MODEL, ffn)
        self.down = nn.Linear(ffn, D_MODEL)

    def forward(self, x, valid, causal):
        b, n, d = x.shape
        qkv = self.qkv(self.ln1(x)).reshape(b, n, 3, HEADS, d // HEADS)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        # Valid tokens always precede right padding, so causal mode needs no key mask.
        mask = None if causal else valid[:, None, None, :]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
        x = x + self.out(y.transpose(1, 2).reshape(b, n, d))
        return x + self.down(F.gelu(self.up(self.ln2(x))))


class _Stack(nn.Module):
    def __init__(self, layers, ffn):
        super().__init__()
        self.blocks = nn.ModuleList([_Block(ffn) for _ in range(layers)])
        self.norm = nn.LayerNorm(D_MODEL)

    def forward(self, x, valid, causal=False):
        bands = torch.arange(0, D_MODEL, 2, dtype=torch.float32, device=x.device)
        freq = torch.exp(-math.log(10000.0) * bands / D_MODEL)
        positions = torch.arange(x.shape[1], dtype=torch.float32, device=x.device)
        phase = positions[:, None] * freq
        pe = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)
        x = x + pe.to(dtype=x.dtype)
        for block in self.blocks:
            x = block(x, valid, causal)
        return self.norm(x)


def _positive(raw):
    return (F.softplus(raw.float()) + 1e-4).clamp(1e-4, 16.0)


class _Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, D_MODEL)
        self.stack = _Stack(6, 768)
        self.center = nn.Linear(D_MODEL, LATENT)
        self.spread = nn.Linear(D_MODEL, LATENT)

    def forward(self, state):
        ids, _ = _pack((BOS, state, EOS))
        h = self.stack(self.embed(ids), ids.ne(PAD))[:, 0]
        mu = self.center(h).float()
        return mu, _positive(self.spread(h)) if self.spread is not None else None


class _InputProjection(nn.Module):
    """Linear map of [centre, log-width] to the model width, with the weight split in two halves."""

    def __init__(self):
        super().__init__()
        base = nn.Linear(2 * LATENT, D_MODEL)
        self.left = nn.Parameter(base.weight[:, :LATENT].detach().contiguous().clone())
        self.right = nn.Parameter(base.weight[:, LATENT:].detach().contiguous().clone())
        self.bias = base.bias

    def forward(self, center, log_width):
        both = torch.cat((center, log_width), dim=-1)
        return F.linear(both, torch.cat((self.left, self.right), dim=1), self.bias)


class _Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = _InputProjection()
        self.stack = _Stack(2, 768)
        self.center = nn.Linear(D_MODEL, LATENT)
        self.spread = nn.Linear(D_MODEL, LATENT)

    def forward(self, mu, logv, action, embed, point):
        ids, _ = _pack((action, EOS))
        h0 = self.project(mu, logv).unsqueeze(1)
        h = torch.cat((h0, embed(ids)), dim=1)
        valid = torch.cat((ids.new_ones((len(ids), 1), dtype=torch.bool), ids.ne(PAD)), dim=1)
        h = self.stack(h, valid)[:, 0]
        return self.center(h).float(), None if point else _positive(self.spread(h))


class CloudArm(nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.arm = 'M'
        self.seed = seed
        self.updates = 0
        self.encoder = _Encoder()
        self.pred = _Predictor()
        self.target = deepcopy(self.encoder).requires_grad_(False)
        self.action_embed = None
        self.register_parameter('global_raw', None)
        # Stored as log(tau) with a constant initial value, so construction draws no random numbers.
        self.log_tau = nn.Parameter(torch.tensor(math.log(TAU_INIT)))
        self.lambda_cov = None

    def state_encoder(self, inference=False):
        return self.target if inference and self.target is not None else self.encoder

    def target_encoder(self):
        return self.target if self.target is not None else self.encoder

    def predict(self, pre, action, inference=False):
        mu, v = self.state_encoder(inference)(pre)
        point = self.arm == 'D'
        logv = torch.zeros_like(mu) if point else v.log()
        embedding = self.action_embed if self.action_embed is not None else self.encoder.embed
        m, w = self.pred(mu, logv, action, embedding, point)
        if self.arm in RESIDUAL_ARMS:
            # Residual centre from the encoder that fed the predictor (online in training, target in scoring).
            m = mu + m
        if point:
            w = (F.softplus(self.global_raw.float()) + 1e-4).expand_as(m)
        return mu, m, w


def checked_lambda_cov(name, value):
    """lambda_cov must be given for training. None builds the weights only; such an M or D cannot train."""
    if value is None:
        return None
    if name not in COV_LOSS_ARMS:
        raise ValueError(f'lambda_cov does not apply to arm {name}')
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError('lambda_cov must be a finite positive number')
    return float(value)


def make_arm(name, seed, m_step0=None, *, lambda_cov):
    name = name.upper()
    if name not in ARMS:
        raise ValueError(f'unknown arm: {name}')
    lambda_cov = checked_lambda_cov(name, lambda_cov)
    if m_step0 is not None and (m_step0.arm != 'M' or m_step0.seed != seed or m_step0.updates):
        raise ValueError('m_step0 must be the unchanged M arm built from the same seed')
    # Construct on CPU under a forked RNG so that no other device's generator is reseeded.
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.random.default_generator.manual_seed(seed)
        if m_step0 is None:
            m_step0 = CloudArm(seed)
        arm = m_step0 if name == 'M' else deepcopy(m_step0)
    arm.arm = name
    arm.lambda_cov = lambda_cov
    if name == 'M0':
        arm.log_tau = None
    elif name == 'A':
        arm.target = None
        arm.action_embed = deepcopy(arm.encoder.embed)
        arm.encoder.requires_grad_(False)
    elif name == 'D':
        arm.encoder.spread = None
        arm.target = deepcopy(arm.encoder).requires_grad_(False)
        arm.pred.spread.requires_grad_(False)
        arm.pred.project.right.requires_grad_(False)
        # Unit initial global variance.
        initial = math.log(math.expm1(1.0 - 1e-4))
        arm.global_raw = nn.Parameter(arm.encoder.center.weight.new_full((LATENT,), initial))
    return arm


def make_arms(seed, names=ARMS):
    """All arms from identical initial weights (paired initialisation); these copies have no lambda_cov and cannot train."""
    m = make_arm('M', seed, lambda_cov=None)
    return {name: make_arm(name, seed, m_step0=m, lambda_cov=None) for name in names}


@torch.no_grad()
def after_step(model):
    """Call after each optimiser step: EMA update of the target encoder (where present)."""
    if model.arm in ('M', 'M0', 'D'):
        online = dict(model.encoder.named_parameters())
        for key, value in model.target.named_parameters():
            value.lerp_(online[key], EMA_RATE)
    model.updates += 1


def parameter_counts(model):
    """Return (total, nominal-trainable, effective-trainable) counts, excluding the target encoder."""
    online = [(key, p) for key, p in model.named_parameters() if not key.startswith('target.')]
    total = sum(p.numel() for _, p in online)
    effective = sum(p.numel() for _, p in online if p.requires_grad)
    nominal = effective + (model.pred.project.right.numel() if model.arm == 'D' else 0)
    return total, nominal, effective


def _kl(mu, var, m, w):
    """KL(N(mu, var) || N(m, w)), averaged over latent dimensions."""
    return 0.5 * ((w.log() - var.log()) + (var + (mu - m).square()) / w - 1).mean(-1)


def _hinge(mu):
    """Anti-collapse term: penalise per-dimension batch std below 1 (population variance over the batch)."""
    return (1.0 - (mu.float().var(dim=0, unbiased=False) + 1e-4).sqrt()).clamp_min(0).mean()


def _kl_sum_pairs(mu, var, m, w):
    """cost[i, j]: KL(N(mu_j, var_j) || N(m_i, w_i)) summed over dimensions, for every prediction i and cloud j."""
    m, w = m[:, None], w[:, None]
    return 0.5 * ((w.log() - var.log()) + (var + (mu - m).square()) / w - 1).sum(-1)


def _changed_rows(pre, post):
    """True where the post-state tokens differ from the pre-state tokens (rows padded with PAD)."""
    width = max(pre.shape[1], post.shape[1])
    pre = F.pad(pre, (0, width - pre.shape[1]), value=PAD)
    post = F.pad(post, (0, width - post.shape[1]), value=PAD)
    return pre.ne(post).any(1)


def _contrastive(m, w, rows, post_mu, post_var, pre_mu, pre_var, changed, log_tau):
    """Per-row in-batch cross-entropy for predictions m, w of the batch rows `rows`.

    Row i's candidates are every post-state cloud in the batch (its positive is column i) and, only when the
    action changed the state, its own pre-state cloud as an extra negative. Candidate clouds come from the
    target encoder without gradient. logits = -cost / tau, tau = exp(log_tau).
    """
    tau = log_tau.exp()
    batch = -_kl_sum_pairs(post_mu, post_var, m, w) / tau
    own_mu, own_var = pre_mu[rows], pre_var[rows]
    own = -(0.5 * ((w.log() - own_var.log()) + (own_var + (own_mu - m).square()) / w - 1).sum(-1)) / tau
    own = own.masked_fill(~changed[rows], float('-inf'))
    return F.cross_entropy(torch.cat((batch, own[:, None]), dim=1), rows, reduction='none')


def _offdiag_cov(mu):
    """Sum of squared off-diagonal entries of the in-batch covariance of the centres, divided by LATENT."""
    if len(mu) < 2:
        raise ValueError('L_cov needs at least two rows')
    with torch.autocast(mu.device.type, enabled=False):
        z = mu.float()
        z = z - z.mean(0)
        cov = z.T @ z / (len(z) - 1)
        off = cov.masked_fill(torch.eye(len(cov), dtype=torch.bool, device=cov.device), 0)
        return off.square().sum() / LATENT


def _cov_weight(model):
    if model.lambda_cov is None:
        raise ValueError(f'{model.arm}: lambda_cov must be set before training')
    return model.lambda_cov


def _check_candidates(pre, candidates):
    if candidates is None or candidates.ndim != 3 or candidates.shape[:2] != (len(pre), 10):
        raise ValueError('expected a [batch, 10, state-length] candidate tensor')


def loss_parts(model, pre, action, post):
    """Return the differentiable total, then L_pred, L_var (hinge), L_nce and L_cov.

    L_nce and L_cov are zero for M0. A records L_cov without adding it to the total.
    """
    arm = model.arm
    mu, m, w = model.predict(pre, action)
    encoder = model.target_encoder()
    with torch.no_grad():
        actual, var = encoder(post)
        if arm == 'D':
            var = torch.ones_like(actual)
    pred = _kl(actual, var, m, w).mean()
    hinge = _hinge(mu)
    if arm == 'M0':
        zero = pred.new_zeros(())
        return pred + hinge, pred, hinge, zero, zero
    with torch.no_grad():
        before, before_var = encoder(pre)
        if arm == 'D':
            before_var = torch.ones_like(before)
    rows = torch.arange(len(pre), device=pre.device)
    nce = _contrastive(m, w, rows, actual, var, before, before_var, _changed_rows(pre, post), model.log_tau).mean()
    cov = _offdiag_cov(mu)
    total = pred + hinge
    if arm in COV_LOSS_ARMS:
        total = total + _cov_weight(model) * cov
    return total + NCE_WEIGHT * nce, pred, hinge, nce, cov


@torch.no_grad()
def scores(model, pre, action, candidates):
    """Cost of each of 10 candidate next states per row (smaller is better); shape [batch, 10]."""
    _check_candidates(pre, candidates)
    _, m, w = model.predict(pre, action, inference=True)
    encoder = model.target_encoder()
    costs = []
    for state in candidates.unbind(1):
        actual, var = encoder(state)
        if model.arm == 'D':
            var = torch.full_like(actual, 1e-4)
        costs.append(_kl(actual, var, m, w))
    result = torch.stack(costs, dim=1)
    if not bool(torch.isfinite(result).all()):
        raise FloatingPointError('non-finite candidate score')
    return result


def best_set(raw_scores):
    """Boolean mask of the lowest-cost candidate(s) per row."""
    return raw_scores.eq(raw_scores.amin(1, keepdim=True))
