import math
import os
import sys
import torch

from ref_g1_models import FormS, normalize_rows

EPS = 1e-9

CONFIGS = {
    "cfgA": {
        "K": 3,
        "C": 4,
        "N": 120,
        "d": 8,
        "chi_list": [1, 4, 4, 4],
        "q": 2,
        "m": 2,
        "data_seed": 1234,
    },
    "cfgB": {
        "K": 4,
        "C": 8,
        "N": 64,
        "d": 8,
        "chi_list": [1, 4, 4, 4, 4],
        "q": 2,
        "m": 2,
        "data_seed": 1234,
    },
}


class TeeLogger:
    """Write stdout to both the terminal and a UTF-8 log file."""

    def __init__(self, log_path: str):
        self.log_path = log_path
        self._orig_stdout = None
        self._file = None

    def __enter__(self):
        parent = os.path.dirname(self.log_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._file = open(self.log_path, "w", encoding="utf-8")
        self._orig_stdout = sys.stdout
        sys.stdout = self
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout = self._orig_stdout
        if self._file is not None:
            self._file.flush()
            self._file.close()
            self._file = None

    def write(self, data: str):
        self._orig_stdout.write(data)
        self._file.write(data)

    def flush(self):
        self._orig_stdout.flush()
        if self._file is not None:
            self._file.flush()


def setup_runtime():
    """Apply fixed runtime thread setting required by BRIEF.md."""
    torch.set_num_threads(4)


def get_device() -> torch.device:
    """Return CUDA device if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def max_cuda_memory_bytes() -> int:
    """Return peak CUDA allocated bytes (0 if CUDA is unavailable)."""
    if torch.cuda.is_available():
        return int(torch.cuda.max_memory_allocated())
    return 0


def generate_class_data(
    N: int,
    C: int,
    d: int,
    seed: int = 1234,
    class_counts: list[int] | None = None,
    dtype: torch.dtype = torch.float32,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Generate unit-normalized class embeddings and integer class labels.

    Class centres c_1..c_C are drawn uniformly on the unit sphere in R^d,
    and each entity x of class y receives normalize(c_y + 0.5 * xi / sqrt(d))
    with xi ~ N(0, I_d). Generated in float64 on CPU for reproducibility.
    """
    if device is None:
        device = torch.device("cpu")
    if class_counts is None:
        if N % C != 0:
            raise ValueError(f"N={N} must be divisible by C={C} when class_counts is None.")
        class_counts = [N // C] * C
    else:
        if len(class_counts) != C or sum(class_counts) != N:
            raise ValueError("Invalid class_counts for N and C.")

    gen = torch.Generator(device="cpu").manual_seed(seed)
    z_c = torch.randn((C, d), generator=gen, dtype=torch.float64)
    centres = normalize_rows(z_c)

    label_list = []
    for c, cnt in enumerate(class_counts):
        label_list.extend([c] * cnt)
    labels = torch.tensor(label_list, dtype=torch.int64)

    xi = torch.randn((N, d), generator=gen, dtype=torch.float64)
    raw = centres[labels] + (0.5 / math.sqrt(d)) * xi
    U = normalize_rows(raw)
    return U.to(device=device, dtype=dtype), labels.to(device=device)


def embedding_cosine_stats(U: torch.Tensor, labels: torch.Tensor) -> tuple[float, float]:
    """Compute mean within-class and between-class cosine over distinct pairs (i != j)."""
    U64 = U.detach().to(torch.float64)
    U64 = normalize_rows(U64)
    cos_mat = U64 @ U64.T
    N = U64.shape[0]
    eye = torch.eye(N, dtype=torch.bool, device=U64.device)
    same = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~eye)
    diff = (labels.unsqueeze(0) != labels.unsqueeze(1)) & (~eye)
    within = cos_mat[same].mean().item()
    between = cos_mat[diff].mean().item()
    return float(within), float(between)


def make_form_s(
    K: int,
    d: int,
    chi_list: list[int],
    q: int,
    m: int,
    seed: int,
    dtype: torch.dtype = torch.float32,
    device: torch.device | None = None,
) -> FormS:
    """Instantiate FormS deterministically on CPU, then move to target dtype and device."""
    if device is None:
        device = torch.device("cpu")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = FormS(K=K, d=d, chi_list=chi_list, q=q, m=m)
    return model.to(device=device, dtype=dtype)


def build_T4_list(model: FormS) -> list[torch.Tensor]:
    """
    Build 4D site tensors T4_k of shape (out_dim, q, chi_prev, d) from model.get_T_list().
    At the last site k = K - 1, slices to the first m output rows.
    """
    T_list = model.get_T_list()
    T4_list = []
    for k in range(model.K):
        chi_prev = model.chi_list[k]
        chi_next = model.chi_list[k + 1]
        if k == model.K - 1:
            T4_list.append(
                T_list[k][: model.m * model.q, :].view(model.m, model.q, chi_prev, model.d)
            )
        else:
            T4_list.append(T_list[k].view(chi_next, model.q, chi_prev, model.d))
    return T4_list


def exact_mu(
    model: FormS, U_D: torch.Tensor, T4_list: list[torch.Tensor] | None = None
) -> torch.Tensor:
    """Exact mean mu(D^K) = mean_{x in D^K} G(x) for finite entity set U_D."""
    if T4_list is None:
        T4_list = build_T4_list(model)
    n = U_D.shape[0]
    s = torch.ones((1, 1), dtype=U_D.dtype, device=U_D.device)
    for k in range(model.K):
        Tk = T4_list[k]
        c1, q, c0, _ = Tk.shape
        M = torch.einsum("ni,bqai->nbqa", U_D, Tk)
        M_flat = M.reshape(n, c1 * q, c0)
        Ms = torch.matmul(M_flat, s)
        Ms_r = Ms.view(n, c1, q * c0)
        M_r = M.reshape(n, c1, q * c0)
        s = torch.bmm(Ms_r, M_r.transpose(1, 2)).mean(dim=0)
    return torch.diagonal(s).sum()


def exact_nu(
    model: FormS, U_D: torch.Tensor, T4_list: list[torch.Tensor] | None = None
) -> torch.Tensor:
    """Exact second moment nu(D^K) = mean_{x in D^K} G(x)^2 via the two-copy channel."""
    if T4_list is None:
        T4_list = build_T4_list(model)
    n = U_D.shape[0]
    W = torch.ones((1, 1, 1, 1), dtype=U_D.dtype, device=U_D.device)
    for k in range(model.K):
        Tk = T4_list[k]
        c1, q, c0, _ = Tk.shape
        M = torch.einsum("ni,bqai->nbqa", U_D, Tk)
        M_flat = M.reshape(n, c1 * q, c0)
        M_r = M.reshape(n, c1, q * c0)

        # Copy 1 acts on (a1, a1') -> (b1, b1')
        W1 = W.permute(0, 2, 1, 3).reshape(c0, c0 * c0 * c0)
        Y1 = torch.matmul(M_flat, W1)
        Y1_t = Y1.view(n, c1, q * c0, c0 * c0).transpose(1, 2).reshape(n, q * c0, c1 * c0 * c0)
        W_mid = torch.bmm(M_r, Y1_t)  # (n, b1', b1 * a2 * a2')

        # Copy 2 acts on (a2, a2') -> (b2, b2')
        W2 = W_mid.view(n, c1 * c1, c0 * c0).transpose(1, 2).reshape(n, c0, c0 * c1 * c1)
        Y2 = torch.bmm(M_flat, W2)
        Y2_t = Y2.view(n, c1, q * c0, c1 * c1).transpose(1, 2).reshape(n, q * c0, c1 * c1 * c1)
        Out = torch.bmm(M_r, Y2_t)  # (n, b2', b2 * b1' * b1)

        W = Out.view(n, c1, c1, c1, c1).permute(0, 4, 2, 3, 1).mean(dim=0)

    m = model.m
    return torch.diagonal(W.reshape(m * m, m * m)).sum()


def exact_guarded(
    model: FormS,
    U: torch.Tensor,
    labels: torch.Tensor,
    C: int,
    eps: float = EPS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute exact differentiable guarded p=2 quantifier metrics:
    (r1, r2, A1, A2, Sat).
    """
    T4_list = build_T4_list(model)
    K = model.K
    N = U.shape[0]

    class_counts = [int((labels == c).sum().item()) for c in range(C)]
    n_c_K = [cnt ** K for cnt in class_counts]
    S_size = sum(n_c_K)
    N_K = N ** K
    if S_size == 0 or S_size == N_K:
        raise ValueError("Both S and M must be non-empty.")

    r1 = torch.zeros((), dtype=U.dtype, device=U.device)
    sum_p_nu = torch.zeros((), dtype=U.dtype, device=U.device)
    for c in range(C):
        Uc = U[labels == c]
        mu_c = exact_mu(model, Uc, T4_list=T4_list)
        nu_c = exact_nu(model, Uc, T4_list=T4_list)
        w_c = n_c_K[c] / S_size
        p_c = n_c_K[c] / N_K
        r1 = r1 + w_c * (1.0 - 2.0 * mu_c + nu_c)
        sum_p_nu = sum_p_nu + p_c * nu_c

    nu_all = exact_nu(model, U, T4_list=T4_list)
    p_S = S_size / N_K
    r2 = (nu_all - sum_p_nu) / (1.0 - p_S)

    A1 = 1.0 - torch.sqrt(r1.clamp_min(0.0) + eps)
    A2 = 1.0 - torch.sqrt(r2.clamp_min(0.0) + eps)
    Sat = 0.5 * (A1 + A2)
    return r1, r2, A1, A2, Sat


class DomainSamplerInfo:
    """Precomputed class partitions and sampling weights on device."""

    def __init__(self, labels: torch.Tensor, C: int, K: int):
        self.labels = labels
        self.C = C
        self.K = K
        self.N = int(labels.shape[0])
        self.device = labels.device

        self.class_entities = [torch.nonzero(labels == c, as_tuple=False).squeeze(-1) for c in range(C)]
        counts = [int(ents.shape[0]) for ents in self.class_entities]
        n_c_K = [cnt ** K for cnt in counts]
        self.S_size = sum(n_c_K)
        self.N_K = self.N ** K
        self.M_size = self.N_K - self.S_size
        self.class_weights = torch.tensor(
            [w / self.S_size for w in n_c_K], dtype=torch.float64, device=self.device
        )

        self.equal_classes = len(set(counts)) == 1
        if self.equal_classes:
            self.n_per_class = counts[0]
            self.class_table = torch.stack(self.class_entities, dim=0)
        else:
            self.n_per_class = 0
            self.class_table = None


def sample_uniform_masked(
    info: DomainSamplerInfo, B: int, generator: torch.Generator
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Draw B tuples uniformly from X^K and return (idx_list, mask_S)."""
    idx = torch.randint(0, info.N, (B, info.K), generator=generator, device=info.device)
    y_tup = info.labels[idx]
    mask_S = (y_tup == y_tup[:, :1]).all(dim=1)
    idx_list = [idx[:, k] for k in range(info.K)]
    return idx_list, mask_S


def eval_uniform_masked(
    model: FormS,
    U: torch.Tensor,
    idx_list: list[torch.Tensor],
    mask_S: torch.Tensor,
    eps: float = EPS,
):
    """
    Evaluate uniform-masked plug-in estimators using FormS.forward_indexed.
    Returns (r1_hat, r2_hat, A1_hat, A2_hat, Sat_hat, loss, any_absent, absent_S, absent_M).
    """
    G = model.forward_indexed([U] * model.K, idx_list)
    n_S = int(mask_S.sum().item())
    n_M = int(G.shape[0]) - n_S
    absent_S = n_S == 0
    absent_M = n_M == 0

    r1_hat = None
    A1_hat = None
    if not absent_S:
        g_S = G[mask_S]
        r1_hat = ((1.0 - g_S) ** 2).mean()
        A1_hat = 1.0 - torch.sqrt(r1_hat.clamp_min(0.0) + eps)

    r2_hat = None
    A2_hat = None
    if not absent_M:
        g_M = G[~mask_S]
        r2_hat = (g_M ** 2).mean()
        A2_hat = 1.0 - torch.sqrt(r2_hat.clamp_min(0.0) + eps)

    if not absent_S and not absent_M:
        Sat_hat = 0.5 * (A1_hat + A2_hat)
    elif absent_S:
        Sat_hat = A2_hat
    else:
        Sat_hat = A1_hat

    loss = 1.0 - Sat_hat
    return r1_hat, r2_hat, A1_hat, A2_hat, Sat_hat, loss, (absent_S or absent_M), absent_S, absent_M


def sample_stratified(
    info: DomainSamplerInfo, B: int, generator: torch.Generator
) -> tuple[list[torch.Tensor], int]:
    """
    Draw B/2 tuples uniformly from S and B/2 uniformly from M (rejection sampling).
    Returns (idx_list, B_half).
    """
    if B % 2 != 0:
        raise ValueError(f"Stratified sampler requires even B, got {B}.")
    B_half = B // 2

    c_idx = torch.multinomial(
        info.class_weights, B_half, replacement=True, generator=generator
    )
    if info.equal_classes:
        r = torch.randint(
            0, info.n_per_class, (B_half, info.K), generator=generator, device=info.device
        )
        idx_S = info.class_table[c_idx.unsqueeze(1), r]
    else:
        idx_S = torch.empty((B_half, info.K), dtype=torch.int64, device=info.device)
        for c in range(info.C):
            mask = c_idx == c
            cnt = int(mask.sum().item())
            if cnt > 0:
                ents = info.class_entities[c]
                r = torch.randint(
                    0, len(ents), (cnt, info.K), generator=generator, device=info.device
                )
                idx_S[mask] = ents[r]

    chunks = []
    got = 0
    while got < B_half:
        need = B_half - got
        cand = torch.randint(
            0, info.N, (need, info.K), generator=generator, device=info.device
        )
        y_cand = info.labels[cand]
        is_M = ~(y_cand == y_cand[:, :1]).all(dim=1)
        valid = cand[is_M]
        if valid.shape[0] > 0:
            chunks.append(valid)
            got += int(valid.shape[0])
    idx_M = torch.cat(chunks, dim=0)[:B_half]

    idx_all = torch.cat([idx_S, idx_M], dim=0)
    idx_list = [idx_all[:, k] for k in range(info.K)]
    return idx_list, B_half


def eval_stratified(
    model: FormS,
    U: torch.Tensor,
    idx_list: list[torch.Tensor],
    B_half: int,
    eps: float = EPS,
):
    """
    Evaluate stratified plug-in estimators using FormS.forward_indexed.
    Returns (r1_hat, r2_hat, A1_hat, A2_hat, Sat_hat, loss).
    """
    G = model.forward_indexed([U] * model.K, idx_list)
    g_S = G[:B_half]
    g_M = G[B_half:]
    r1_hat = ((1.0 - g_S) ** 2).mean()
    r2_hat = (g_M ** 2).mean()
    A1_hat = 1.0 - torch.sqrt(r1_hat.clamp_min(0.0) + eps)
    A2_hat = 1.0 - torch.sqrt(r2_hat.clamp_min(0.0) + eps)
    Sat_hat = 0.5 * (A1_hat + A2_hat)
    loss = 1.0 - Sat_hat
    return r1_hat, r2_hat, A1_hat, A2_hat, Sat_hat, loss


def compute_roc_auc_binary(scores: torch.Tensor, is_pos: torch.Tensor) -> float:
    """Exact tie-aware ROC-AUC of continuous scores separating is_pos=True from False."""
    total_pos = int(is_pos.sum().item())
    total_neg = int(is_pos.numel()) - total_pos
    if total_pos == 0 or total_neg == 0:
        return float("nan")

    scores_sorted, order = torch.sort(scores, descending=False)
    y_sorted = is_pos[order].to(torch.int64)
    del order

    _, counts = torch.unique_consecutive(scores_sorted, return_counts=True)
    del scores_sorted

    y_cumsum = torch.cumsum(y_sorted, dim=0)
    del y_sorted
    end_idx = torch.cumsum(counts, dim=0) - 1
    y_at_end = y_cumsum[end_idx]
    del y_cumsum, end_idx

    pos_g = torch.empty_like(y_at_end)
    pos_g[0] = y_at_end[0]
    if pos_g.shape[0] > 1:
        pos_g[1:] = y_at_end[1:] - y_at_end[:-1]
    del y_at_end

    neg_g = counts - pos_g
    cum_neg_end = torch.cumsum(neg_g, dim=0)
    cum_neg_before = cum_neg_end - neg_g
    auc_num = (
        pos_g.to(torch.float64)
        * (cum_neg_before.to(torch.float64) + 0.5 * neg_g.to(torch.float64))
    ).sum()
    return float((auc_num / (float(total_pos) * float(total_neg))).item())


def brute_force_stats(
    model: FormS,
    U: torch.Tensor,
    labels: torch.Tensor,
    chunk_size: int = 262_144,
    compute_auc: bool = False,
    eps: float = EPS,
) -> dict:
    """
    Evaluate FormS.forward_indexed over all N^K tuples in chunks (no grad).
    Accumulates moments in float64 and optionally computes exact ROC-AUC (S vs M).
    """
    K = model.K
    N = int(U.shape[0])
    total = N ** K
    device = U.device
    U_list = [U] * K

    sum_G_all = 0.0
    sum_G2_all = 0.0
    sum_1mG2_S = 0.0
    sum_G2_M = 0.0
    count_S = 0
    count_M = 0

    if compute_auc:
        all_scores = torch.empty(total, dtype=U.dtype, device=device)
        all_is_S = torch.empty(total, dtype=torch.bool, device=device)
    else:
        all_scores = None
        all_is_S = None

    with torch.no_grad():
        for s in range(0, total, chunk_size):
            e = min(s + chunk_size, total)
            rem = torch.arange(s, e, dtype=torch.int64, device=device)
            idx_list = []
            for _ in range(K):
                idx_list.append(rem % N)
                rem = rem // N
            idx_list.reverse()

            G = model.forward_indexed(U_list, idx_list)
            y0 = labels[idx_list[0]]
            is_S = torch.ones_like(y0, dtype=torch.bool)
            for k in range(1, K):
                is_S &= labels[idx_list[k]] == y0

            G64 = G.to(torch.float64)
            sum_G_all += float(G64.sum().item())
            sum_G2_all += float((G64 * G64).sum().item())

            n_S_c = int(is_S.sum().item())
            n_M_c = (e - s) - n_S_c
            count_S += n_S_c
            count_M += n_M_c
            if n_S_c > 0:
                dS = 1.0 - G64[is_S]
                sum_1mG2_S += float((dS * dS).sum().item())
            if n_M_c > 0:
                gM = G64[~is_S]
                sum_G2_M += float((gM * gM).sum().item())

            if compute_auc:
                all_scores[s:e] = G
                all_is_S[s:e] = is_S

    mu_all = sum_G_all / total
    nu_all = sum_G2_all / total
    r1 = sum_1mG2_S / count_S
    r2 = sum_G2_M / count_M
    A1 = 1.0 - math.sqrt(max(r1, 0.0) + eps)
    A2 = 1.0 - math.sqrt(max(r2, 0.0) + eps)
    Sat = 0.5 * (A1 + A2)

    roc_auc = None
    if compute_auc:
        roc_auc = compute_roc_auc_binary(all_scores, all_is_S)
        del all_scores, all_is_S

    return {
        "mu_all": mu_all,
        "nu_all": nu_all,
        "r1": r1,
        "r2": r2,
        "A1": A1,
        "A2": A2,
        "Sat": Sat,
        "count_S": count_S,
        "count_M": count_M,
        "roc_auc": roc_auc,
    }
