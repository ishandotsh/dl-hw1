import os
import random
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable, Tuple, Optional, Dict, List

SRC_ROOT = Path("data/original")   # each subfolder = class
OUT_ROOT = Path("data")            # will create train/ val/ test/ under this root

TRAIN = 0.8
VAL   = 0.1
TEST  = 0.1
SEED  = 1337

ACTION = "resize"

SIZE       = 224
MODE       = "center-crop"   # "center-crop" | "fit-pad" | "stretch"
INTERP     = "bicubic"       # "lanczos" | "bicubic" | "bilinear"
PAD_COLOR  = "black"
TO_FORMAT  = "jpg"           # "keep" | "jpg" | "png" | "webp" | "bmp" | "tiff"
QUALITY    = 95

WORKERS       = max(1, (os.cpu_count() or 4) - 1)
SKIP_EXISTING = True  # if True, skip if final dest already exists

from PIL import Image, ImageOps

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

def list_images(root: Path) -> Iterable[Path]:
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            yield p

def parse_color(s: str):
    if isinstance(s, tuple):  # already RGB
        return s
    if s.startswith("#"):
        s = s[1:]
    if len(s) in (3, 6):
        try:
            if len(s) == 3:
                s = "".join([c * 2 for c in s])
            r = int(s[0:2], 16)
            g = int(s[2:4], 16)
            b = int(s[4:6], 16)
            return (r, g, b)
        except ValueError:
            pass
    return s  # let PIL parse known names

def has_alpha(img: Image.Image) -> bool:
    if img.mode in ("RGBA", "LA"):
        return True
    if img.mode == "P" and "transparency" in img.info:
        return True
    return False

def remove_alpha(img: Image.Image, bg_color=(0, 0, 0)) -> Image.Image:
    if not has_alpha(img):
        return img.convert("RGB") if img.mode != "RGB" else img
    bg = Image.new("RGB", img.size, bg_color)
    if img.mode in ("RGBA", "LA"):
        alpha = img.getchannel("A")
        bg.paste(img.convert("RGB"), mask=alpha)
        return bg
    if img.mode == "P" and "transparency" in img.info:
        return img.convert("RGBA").convert("RGB")
    return img.convert("RGB")

def interp_from_name(name: str):
    name = name.lower()
    if name == "lanczos":
        return Image.LANCZOS
    if name == "bicubic":
        return Image.BICUBIC
    if name == "bilinear":
        return Image.BILINEAR
    return Image.BICUBIC

def to_format_ext(fmt: str, src_ext: str) -> Tuple[str, str]:
    fmt = fmt.lower()
    if fmt == "keep":
        ext = src_ext.lower()
        if ext == ".jpeg":
            ext = ".jpg"
        if ext not in IMAGE_EXTS:
            ext = ".jpg"
        pil_fmt = {
            ".jpg": "JPEG",
            ".jpeg": "JPEG",
            ".png": "PNG",
            ".bmp": "BMP",
            ".webp": "WEBP",
            ".tif": "TIFF",
            ".tiff": "TIFF",
        }[ext]
        return pil_fmt, ext
    mapping = {
        "jpg": ("JPEG", ".jpg"),
        "jpeg": ("JPEG", ".jpg"),
        "png": ("PNG", ".png"),
        "webp": ("WEBP", ".webp"),
        "bmp": ("BMP", ".bmp"),
        "tiff": ("TIFF", ".tif"),
    }
    if fmt not in mapping:
        raise ValueError(f"Unsupported to-format: {fmt}")
    return mapping[fmt]

def resize_image(
    src_path: Path,
    dst_path: Path,
    size: int = 224,
    mode: str = "center-crop",
    interp_name: str = "bicubic",
    pad_color=(0, 0, 0),
    to_format: str = "keep",
    quality: int = 95,
) -> Optional[str]:
    try:
        with Image.open(src_path) as im:
            im = ImageOps.exif_transpose(im)
            interp = interp_from_name(interp_name)

            if mode == "stretch":
                im = im.convert("RGB")
                im = im.resize((size, size), interp)
            elif mode == "center-crop":
                w, h = im.size
                if w == 0 or h == 0:
                    return f"zero-sized image: {src_path}"
                scale = size / min(w, h)
                new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
                im = im.resize((new_w, new_h), interp)
                left = max(0, (new_w - size) // 2)
                top = max(0, (new_h - size) // 2)
                im = im.crop((left, top, left + size, top + size))
                im = remove_alpha(im, pad_color)
            elif mode == "fit-pad":
                w, h = im.size
                if w == 0 or h == 0:
                    return f"zero-sized image: {src_path}"
                scale = size / max(w, h)
                new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
                im = im.resize((new_w, new_h), interp)
                canvas = Image.new("RGB", (size, size), pad_color)
                paste_x = (size - new_w) // 2
                paste_y = (size - new_h) // 2
                if has_alpha(im):
                    canvas.paste(remove_alpha(im, pad_color), (paste_x, paste_y))
                else:
                    canvas.paste(im.convert("RGB"), (paste_x, paste_y))
                im = canvas
            else:
                return f"unknown mode: {mode}"

            pil_fmt, ext = to_format_ext(to_format, src_path.suffix)
            dst_path = dst_path.with_suffix(ext)
            dst_path.parent.mkdir(parents=True, exist_ok=True)

            save_kwargs = {}
            if pil_fmt == "JPEG":
                im = im.convert("RGB")
                save_kwargs.update(dict(quality=quality, optimize=True, subsampling=0))
            elif pil_fmt == "PNG":
                save_kwargs.update(dict(compress_level=6))
            elif pil_fmt == "WEBP":
                save_kwargs.update(dict(quality=quality, method=4))

            im.save(dst_path, format=pil_fmt, **save_kwargs)
        return None
    except Exception as e:
        return f"{type(e).__name__}: {e}"

def link_copy_move(src: Path, dst: Path, action: str) -> Optional[str]:
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if action == "symlink":
            if dst.exists():
                return None
            dst.symlink_to(src.resolve())
        elif action == "copy":
            shutil.copy2(src, dst)
        elif action == "move":
            shutil.move(str(src), str(dst))
        else:
            return f"unknown action: {action}"
        return None
    except Exception as e:
        return f"{type(e).__name__}: {e}"

# Task: (action, split, class_name, src_path)
def worker(task):
    action, split, class_name, src_path = task

    dst_dir = OUT_ROOT / split / class_name
    dst_path = dst_dir / src_path.name

    # For resize and skip check, consider final extension
    try:
        _, ext = to_format_ext(TO_FORMAT, src_path.suffix)
    except Exception:
        ext = src_path.suffix
    final_dst = (dst_dir / src_path.stem).with_suffix(ext) if action == "resize" else dst_path

    if SKIP_EXISTING and final_dst.exists():
        return ("skipped", split, class_name, src_path)

    if action == "resize":
        err = resize_image(
            src_path,
            dst_path,
            size=SIZE,
            mode=MODE,
            interp_name=INTERP,
            pad_color=parse_color(PAD_COLOR),
            to_format=TO_FORMAT,
            quality=QUALITY,
        )
        return ("error", split, class_name, src_path, err) if err else ("ok", split, class_name, src_path)
    else:
        err = link_copy_move(src_path, dst_path, action)
        return ("error", split, class_name, src_path, err) if err else ("ok", split, class_name, src_path)

def per_class_split(img_paths: List[Path], train: float, val: float, test: float, seed: int) -> Dict[str, List[Path]]:
    assert abs(train + val + test - 1.0) < 1e-9
    rnd = random.Random(seed)
    imgs = img_paths[:]
    rnd.shuffle(imgs)
    n = len(imgs)
    n_train = int(n * train)
    n_val = int(n * val)
    return {
        "train": imgs[:n_train],
        "val": imgs[n_train:n_train + n_val],
        "test": imgs[n_train + n_val:],
    }

def build_tasks() -> Tuple[List[tuple], Dict[str, Dict[str, int]]]:
    if not SRC_ROOT.exists():
        raise SystemExit(f"Source directory not found: {SRC_ROOT}")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    # group by top-level class
    by_class: Dict[str, List[Path]] = {}
    for p in list_images(SRC_ROOT):
        rel = p.relative_to(SRC_ROOT)
        if not rel.parts:
            continue
        cls = rel.parts[0]
        by_class.setdefault(cls, []).append(p)

    tasks: List[tuple] = []
    counts: Dict[str, Dict[str, int]] = {}
    for cls, imgs in sorted(by_class.items()):
        splits = per_class_split(imgs, TRAIN, VAL, TEST, SEED)
        counts[cls] = {k: len(v) for k, v in splits.items()}
        for split_name, paths in splits.items():
            for src in paths:
                tasks.append((ACTION, split_name, cls, src))
    return tasks, counts

def main():
    if abs(TRAIN + VAL + TEST - 1.0) > 1e-9:
        raise SystemExit("TRAIN + VAL + TEST must sum to 1")

    tasks, counts = build_tasks()
    total = len(tasks)
    if total == 0:
        print("No images found.")
        return

    print(f"Classes: {len(counts)}")
    for cls in sorted(counts):
        c = counts[cls]
        print(f"{cls}: train={c['train']} val={c['val']} test={c['test']} total={c['train']+c['val']+c['test']}")

    print(f"\nAction: {ACTION}")
    if ACTION == "resize":
        print(f"Resize -> {SIZE}x{SIZE} using {MODE} ({INTERP}), format={TO_FORMAT}, quality={QUALITY}")
    print(f"Output: {OUT_ROOT}  -> train/ val/ test/")
    print(f"Workers: {WORKERS}; skip-existing: {SKIP_EXISTING}\n")

    ok = skipped = err = 0
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        futures = [ex.submit(worker, t) for t in tasks]
        for i, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            status = res[0]
            if status == "ok":
                ok += 1
            elif status == "skipped":
                skipped += 1
            else:
                err += 1
                if err <= 10:
                    _, split, cls, src_path, msg = res
                    print(f"Error [{split}/{cls}]: {src_path} -> {msg}")
            if i % 500 == 0 or i == total:
                print(f"Progress: {i}/{total} (ok={ok}, skipped={skipped}, err={err})")

    print(f"\nDone. Processed={ok}, Skipped={skipped}, Errors={err}")
    print(f"Train dir: {OUT_ROOT/'train'}")
    print(f"Val dir:   {OUT_ROOT/'val'}")
    print(f"Test dir:  {OUT_ROOT/'test'}")

if __name__ == "__main__":
    main()
