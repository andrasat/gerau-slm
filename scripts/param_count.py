"""Print the parameter budget table for the four approved model configs.

Run from the repo root:  .venv/bin/python scripts/param_count.py

Uses only the standard library plus the editable-installed `slm` package.
"""

from slm.config import count_params, dense_large, dense_small, routed, router_params


def main() -> None:
    small = dense_small()
    large = dense_large()
    routed_cfg = routed("learned")

    small_c = count_params(small)
    large_c = count_params(large)
    routed_c = count_params(routed_cfg)

    # Tied embedding/LM head shared by all variants (same vocab and d_model).
    emb = small_c.embedding

    rows = [
        ("Dense-Small", f"{small_c.non_embedding:,}", f"{emb:,}", f"{small_c.total:,}"),
        ("Dense-Large", f"{large_c.non_embedding:,}", f"{emb:,}", f"{large_c.total:,}"),
        ("Routed (stored)", f"{routed_c.non_embedding:,}", f"{emb:,}", f"{routed_c.total:,}"),
        ("Routed (active/token)", f"{routed_c.active_non_embedding:,}", "-", "-"),
    ]
    headers = ("Variant", "Non-embedding", "Embedding/tied head", "Total")

    # Column widths so the table stays aligned as the numbers change.
    widths = [max(len(r[i]) for r in (headers, *rows)) for i in range(4)]

    def fmt(cells: tuple[str, ...]) -> str:
        return "  ".join(
            cell.ljust(width) if i == 0 else cell.rjust(width)
            for i, (cell, width) in enumerate(zip(cells, widths))
        )

    print(f"Tied embedding/LM head: {small.vocab_size} x {small.d_model} = {emb:,}")
    print(
        f"Routed router params: "
        f"{len(routed_cfg.routed_layers)} x ({routed_cfg.d_model} x {routed_cfg.n_experts}) "
        f"= {router_params(routed_cfg):,}"
    )
    print()
    print(fmt(headers))
    print(fmt(tuple("-" * w for w in widths)))
    for row in rows:
        print(fmt(row))


if __name__ == "__main__":
    main()
