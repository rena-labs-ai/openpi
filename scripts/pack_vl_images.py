"""Pack a vision-language set's images into <set>/images.zip (stored, not compressed: they are JPEGs), which
training.vl_data reads from where an image is not on disk. For clusters that cap how many files one keeps: copy a
packed set as its samples, held-out samples and images.zip, without its images folder.

    uv run scripts/pack_vl_images.py --sets $HF_LEROBOT_HOME/vl/argus_molmo_allcams [MORE_SETS ...]
"""

import pathlib
import zipfile

import tyro


def main(sets: list[pathlib.Path]) -> None:
    for root in sets:
        images = sorted((root / "images").iterdir())
        archive = root / "images.zip"
        tmp = archive.with_suffix(".zip.part")
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
            for image in images:
                z.write(image, f"images/{image.name}")
        with zipfile.ZipFile(tmp) as z:
            if len(z.namelist()) != len(images):
                raise RuntimeError(f"{tmp}: {len(z.namelist())} of {len(images)} images packed")
        tmp.rename(archive)
        print(f"{root.name}: {len(images)} images -> {archive} ({archive.stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    tyro.cli(main)
