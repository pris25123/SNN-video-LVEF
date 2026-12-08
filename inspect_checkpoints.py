
import torch
import os

files = {
    "CNN": "best.pt",
    "Fine-tuned SNN": "snn_checkpoint_epoch_24.pt"
}

for name, path in files.items():
    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    if not os.path.exists(path):
        print("FILE NOT FOUND:", path)
        continue

    ckpt = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    print("File size:", round(os.path.getsize(path) / 1e6, 2), "MB")
    print("Checkpoint type:", type(ckpt))

    if isinstance(ckpt, dict):
        print("Checkpoint keys:", list(ckpt.keys()))

        for key in [
            "epoch", "val_mae", "val_rmse",
            "val_r2", "best_r2", "settings"
        ]:
            if key in ckpt:
                print(f"\n{key}:")
                print(ckpt[key])

        state = ckpt.get("state_dict", ckpt)

        if isinstance(state, dict):
            print("\nNumber of parameter tensors:", len(state))
            print("First 10 parameter names:")

            for key in list(state.keys())[:10]:
                value = state[key]
                if torch.is_tensor(value):
                    print(key, tuple(value.shape))

    del ckpt
