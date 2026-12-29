import argparse
import statistics
import time
import torch

from aml_walks import TemporalWalkIndex, count_walks
from g4a2_common import WalkClassifier, load_aml_npz
from axw_core import D_DEFAULT, EPS, K_DEFAULT, enumerate_S, exact_axioms


def main():
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--chunk-size", type=int, default=100_000)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )

    t0 = time.perf_counter()
    data = load_aml_npz()
    n_train = data["n_train"]
    src = data["src"][:n_train]
    dst = data["dst"][:n_train]
    t = data["t"][:n_train]
    label = data["label"][:n_train]
    X_train = torch.from_numpy(data["X_edge"][:n_train]).to(
        device=device, dtype=torch.float32
    )
    feat_dim = X_train.shape[1]
    del data

    index = TemporalWalkIndex(src, dst, t, D_DEFAULT, device=device)
    counts = count_walks(index, K_DEFAULT)
    N_w = int(round(counts[0].sum().item()))
    del counts
    S_walks = enumerate_S(index, label, K=K_DEFAULT)
    print(
        f"Setup done in {time.perf_counter() - t0:.2f}s | device={device} "
        f"E={n_train:,} N_w={N_w:,} |S|={S_walks.shape[0]:,} chunk_size={args.chunk_size}"
    )

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    model = WalkClassifier(feat_dim=feat_dim, mode="exact", K=K_DEFAULT).to(device)
    params = list(model.encoder.parameters()) + list(model.W.parameters())
    optimizer = torch.optim.Adam(params, lr=0.01)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    step_times = []
    for step in range(1, args.steps + 1):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ts = time.perf_counter()

        model.train()
        optimizer.zero_grad(set_to_none=True)
        U = model.encode_all(X_train, chunk_size=500_000)
        res = exact_axioms(
            model.W,
            U,
            index,
            S_walks,
            N_w=N_w,
            chunk_size=args.chunk_size,
            eps=EPS,
        )
        loss = 1.0 - res["Sat"]
        loss.backward()
        optimizer.step()

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.perf_counter() - ts
        step_times.append(dt)
        print(
            f"step={step} loss={loss.item():.6f} A1={res['A1'].item():.6f} "
            f"A2={res['A2'].item():.6f} Sat={res['Sat'].item():.6f} time={dt:.3f}s"
        )

    peak_bytes = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    )
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    mean_s = statistics.mean(step_times)
    med_s = statistics.median(step_times)
    print(f"GPU: {gpu_name} | torch={torch.__version__}")
    print(f"s/step: mean={mean_s:.3f}s median={med_s:.3f}s")
    print(
        f"torch.cuda.max_memory_allocated(): {peak_bytes} bytes "
        f"({peak_bytes / (1024 ** 3):.3f} GB)"
    )


if __name__ == "__main__":
    main()
