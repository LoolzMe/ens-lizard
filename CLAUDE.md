# AI Coding Assistant Instructions

- Keep Vlad changes within `src/vlad/` and `notebooks/vlad/`.
- Keep Artem changes within `src/artyom/` and `notebooks/artyom/`.
- Never push directly to `main`.
- Never commit `.npz` files under `data/snapshots/`.
- Never commit `lizard_sim/` or environment directories.
- Keep every `cupy` import strictly inside `src/vlad/cuda_rd.py`.
- Use `src/shared/io_contract.py` for 3D solver input and output.
- Use `src/shared/parameters.py` for shared scientific constants.
- Do not add placeholders, TODO markers, pass statements, or stub implementations.
