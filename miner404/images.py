import base64
import io

import numpy as np
from PIL import Image

CLOSEUP_SIDE = 1024
VIEW_MIN, VIEW_MAX = 512, 768
SHEET_TILE = 384
ZOOM_SIDE = 768  # an enlarged area of the photo
ZOOM_MIN = 128  # the smallest area of the photo worth enlarging, in photo pixels (a smaller object: the close-up shows it all)
ZOOM_SCALE = 512  # the object's longer side in the image the areas are measured on
ZOOM_FLOOR, ZOOM_CAP = 64, 512  # edge strength (a difference of luma x16): ignored up to the floor, counted at most the cap above it
ZOOM_PLACES = (("upper left", "upper middle", "upper right"), ("middle left", "centre", "middle right"),
               ("lower left", "lower middle", "lower right"))


def png_data_url(image: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(image).decode("ascii")


def data_url(image: bytes) -> str:
    kind = "jpeg" if image.startswith(b"\xff\xd8") else "png"
    return f"data:image/{kind};base64," + base64.b64encode(image).decode("ascii")


def to_jpeg(image: Image.Image | bytes) -> bytes:
    if isinstance(image, bytes):
        image = Image.open(io.BytesIO(image))
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, "JPEG", quality=90, subsampling=0)
    return buffer.getvalue()


def zoomed_views(grid: bytes, columns: int = 2, rows: int = 2) -> list[bytes]:
    image = Image.open(io.BytesIO(grid)).convert("RGB")
    pixels = np.asarray(image)
    width, height = image.width // columns, image.height // rows
    boxes: list[tuple[int, int, int, int] | None] = []
    for row in range(rows):
        for column in range(columns):
            top, left = row * height, column * width
            mask = (pixels[top:top + height, left:left + width] < 250).any(axis=2)
            ys, xs = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
            boxes.append((left + int(xs[0]), top + int(ys[0]), left + int(xs[-1]) + 1, top + int(ys[-1]) + 1)
                         if ys.size else None)
    sides = [max(box[2] - box[0], box[3] - box[1]) for box in boxes if box is not None]
    side = min(min(width, height), int(max(sides, default=min(width, height)) * 1.16) + 2)
    output = min(VIEW_MAX, max(VIEW_MIN, side))
    views = []
    for index, box in enumerate(boxes):
        row, column = divmod(index, columns)
        tile_left, tile_top = column * width, row * height
        center_x = (box[0] + box[2]) // 2 if box else tile_left + width // 2
        center_y = (box[1] + box[3]) // 2 if box else tile_top + height // 2
        left = min(max(center_x - side // 2, tile_left), tile_left + width - side)
        top = min(max(center_y - side // 2, tile_top), tile_top + height - side)
        crop = image.crop((left, top, left + side, top + side))
        if side != output:
            crop = crop.resize((output, output), Image.Resampling.LANCZOS)
        views.append(to_jpeg(crop))
    return views


def view_sheet(views: list[bytes]) -> bytes:
    gap = 6
    sheet = Image.new("RGB", (2 * SHEET_TILE + gap, 2 * SHEET_TILE + gap), (200, 200, 200))
    for index, view in enumerate(views):
        row, column = divmod(index, 2)
        tile = Image.open(io.BytesIO(view)).convert("RGB").resize((SHEET_TILE, SHEET_TILE), Image.Resampling.LANCZOS)
        sheet.paste(tile, (column * (SHEET_TILE + gap), row * (SHEET_TILE + gap)))
    return to_jpeg(sheet)


def object_closeup(image: bytes) -> bytes | None:
    photo = Image.open(io.BytesIO(image)).convert("RGB")
    small = np.asarray(photo.resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32)
    border = np.concatenate([small[0], small[-1], small[:, 0], small[:, -1]])
    mask = np.sqrt(((small - np.median(border, axis=0)) ** 2).sum(axis=2)) > 30.0
    if not 0.002 < mask.mean() < 0.9:
        return None
    ys, xs = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    pad = 0.08 * max(int(xs[-1] - xs[0]), int(ys[-1] - ys[0]))
    left, right = max(0.0, xs[0] - pad) / 256, min(256.0, xs[-1] + 1 + pad) / 256
    top, bottom = max(0.0, ys[0] - pad) / 256, min(256.0, ys[-1] + 1 + pad) / 256
    if (right - left) * (bottom - top) > 0.6:
        return None
    crop = photo.crop((int(left * photo.width), int(top * photo.height),
                       int(right * photo.width), int(bottom * photo.height)))
    scale = CLOSEUP_SIDE / max(crop.size)
    return to_jpeg(crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))),
                               Image.Resampling.LANCZOS))


def _smoothed(values: np.ndarray) -> np.ndarray:
    """[1, 2, 1] x [1, 2, 1] smoothing (x16), edge pixels repeated."""
    padded = np.pad(values, 1, mode="edge")
    rows = padded[:-2] + 2 * padded[1:-1] + padded[2:]
    return rows[:, :-2] + 2 * rows[:, 1:-1] + rows[:, 2:]


def _square_sums(values: np.ndarray, radius: int) -> np.ndarray:
    """The sum over the (2r + 1) x (2r + 1) square around each pixel, zeros outside the image."""
    padded = np.pad(values, radius)
    span = 2 * radius + 1
    rows = sum(padded[i:i + values.shape[0]] for i in range(span))
    return sum(rows[:, i:i + values.shape[1]] for i in range(span))


def _third(start: int, side: int, low: int, high: int) -> int:
    """In which third of [low, high) the middle of [start, start + side) lies: 0, 1 or 2; 1 when the span covers all of it."""
    if side >= high - low:
        return 1
    return min(2, max(0, 3 * (2 * start + side - 2 * low) // (2 * (high - low))))


def detail_zooms(image: bytes, count: int = 2) -> list[tuple[bytes, str]]:
    """The photo's most detailed areas, enlarged, each with where it lies on the object: square windows of 0.3 x the object's
    longer side that hold the most oriented edge (lettering, seams, ribs, rims, small parts) inside the object, ranked by edge
    strength x local structure coherence, so grain, fur and noise rank low; at most `count`, not overlapping. Integer
    arithmetic only, so every machine picks the same windows."""
    photo = Image.open(io.BytesIO(image)).convert("RGB")
    width, height = photo.size
    small = np.asarray(photo.resize((256, 256), Image.Resampling.BILINEAR), dtype=np.int64)
    border = np.sort(np.concatenate([small[0], small[-1], small[:, 0], small[:, -1]]), axis=0)
    background = border[(len(border) - 1) // 2] + border[len(border) // 2]  # twice the border's median colour
    found = ((2 * small - background) ** 2).sum(axis=2) > 3600  # farther than 30 from it, as in object_closeup
    if not 131 < int(found.sum()) < 58983:  # the object covers 0.2% to 90% of the photo
        return []
    ys, xs = np.flatnonzero(found.any(axis=1)), np.flatnonzero(found.any(axis=0))
    left, right = int(xs[0]) * width // 256, (int(xs[-1]) + 1) * width // 256
    top, bottom = int(ys[0]) * height // 256, (int(ys[-1]) + 1) * height // 256
    longest = max(right - left, bottom - top)
    side = min(width, height, 3 * longest // 10)
    if side < ZOOM_MIN:
        return []
    box = (max(0, left - side // 2), max(0, top - side // 2), min(width, right + side // 2), min(height, bottom + side // 2))
    size = (max(1, (box[2] - box[0]) * ZOOM_SCALE // longest), max(1, (box[3] - box[1]) * ZOOM_SCALE // longest))
    area = np.asarray(photo.crop(box).resize(size, Image.Resampling.BILINEAR), dtype=np.int64)
    luma = _smoothed((299 * area[..., 0] + 587 * area[..., 1] + 114 * area[..., 2] + 500) // 1000)
    padded = np.pad(luma, 1, mode="edge")
    gx, gy = padded[1:-1, 2:] - padded[1:-1, :-2], padded[2:, 1:-1] - padded[:-2, 1:-1]
    jxx, jyy, jxy = _square_sums(gx * gx, 2), _square_sums(gy * gy, 2), _square_sums(gx * gy, 2)
    trace = jxx + jyy
    spread = (jxx - jyy) ** 2 + 4 * jxy ** 2  # (l1 - l2)^2 of the local structure tensor, at most trace^2
    coherence = np.minimum(spread // np.maximum((trace * trace) >> 16, 1), 65536)  # ((l1 - l2) / (l1 + l2))^2, x65536
    ax, ay = np.abs(gx), np.abs(gy)
    strength = np.clip(np.maximum(ax, ay) + np.minimum(ax, ay) // 2 - ZOOM_FLOOR, 0, ZOOM_CAP)
    inside = _square_sums((((2 * area - background) ** 2).sum(axis=2) > 3600).astype(np.int64), 2) > 0
    energy = (coherence * strength >> 16) * inside
    summed = np.zeros((size[1] + 1, size[0] + 1), dtype=np.int64)
    summed[1:, 1:] = energy.cumsum(axis=0).cumsum(axis=1)
    window = min(size[0], size[1], side * ZOOM_SCALE // longest)
    step = max(1, window // 16)
    tops, lefts = np.meshgrid(np.arange(0, size[1] - window + 1, step), np.arange(0, size[0] - window + 1, step), indexing="ij")
    scores = summed[tops + window, lefts + window] - summed[tops, lefts + window] - summed[tops + window, lefts] + summed[tops, lefts]
    zooms, chosen, across = [], [], np.arange(window)
    for _ in range(count):
        best = int(np.argmax(scores))
        if scores.flat[best] <= 0:
            break
        y, x = int(tops.flat[best]), int(lefts.flat[best])
        part = energy[y:y + window, x:x + window]
        mass = int(part.sum())
        middle_y = min(max(0, y + int((part.sum(axis=1) * across).sum()) // mass - window // 2), size[1] - window)
        middle_x = min(max(0, x + int((part.sum(axis=0) * across).sum()) // mass - window // 2), size[0] - window)
        if all(abs(middle_y - b) >= window or abs(middle_x - a) >= window for b, a in chosen):
            y, x = middle_y, middle_x  # centred on the edges it holds, unless that overlaps an area already taken
        chosen.append((y, x))
        scores = np.where((np.abs(tops - y) < window) & (np.abs(lefts - x) < window), -1, scores)
        x = min(box[0] + x * (box[2] - box[0]) // size[0], width - side)
        y = min(box[1] + y * (box[3] - box[1]) // size[1], height - side)
        tile = photo.crop((x, y, x + side, y + side)).resize((ZOOM_SIDE, ZOOM_SIDE), Image.Resampling.LANCZOS)
        zooms.append((to_jpeg(tile), "the " + ZOOM_PLACES[_third(y, side, top, bottom)][_third(x, side, left, right)]))
    return zooms
