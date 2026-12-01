"""Construct the three fixed 234-token canvases directly from a source image."""

from PIL import Image


CANVAS = (504, 364)
CONTENT = {'stock': CANVAS, 'fit': (484, 363), 'area_control': (494, 356)}
PAD_RGB = (127, 127, 127)


def geometry(source_wh, canvas_wh, arm):
    """Return Pillow half-open coordinates; any odd spare pixel goes right or below."""
    source_w, source_h = source_wh
    canvas = tuple(canvas_wh)
    if arm not in CONTENT:
        raise ValueError(f'Unknown aspect-canvas arm {arm!r}')
    if min(source_w, source_h) <= 0 or 3 * max(source_w, source_h) != 4 * min(source_w, source_h):
        raise ValueError(f'This experiment requires an exact 4:3 source: {source_wh}')
    landscape = source_w > source_h
    expected_canvas = CANVAS if landscape else CANVAS[::-1]
    if canvas != expected_canvas:
        raise ValueError(f'Expected native canvas {expected_canvas} for source {source_wh}, got {canvas}')
    width, height = canvas
    cw, ch = CONTENT[arm] if landscape else CONTENT[arm][::-1]
    left, top = (width - cw) // 2, (height - ch) // 2
    right, bottom = left + cw, top + ch
    return {'source_wh': [source_w, source_h], 'canvas_wh': [width, height],
            'content_wh': [cw, ch], 'content_pixels': cw * ch,
            'content_box': [left, top, right, bottom],
            'pad_ltrb': [left, top, width - right, height - bottom]}


def render(source, canvas_wh, arm):
    """Apply the pinned Qwen RGB conversion, a single bicubic resize, and optional flat padding."""
    g = geometry(source.size, canvas_wh, arm)
    # Qwen fetch_image composites RGBA onto white, then uses Pillow's bicubic
    # default for RGB. This form also works in the CPU-only data environment.
    if source.mode == 'RGBA':
        rgb = Image.new('RGB', source.size, (255, 255, 255))
        rgb.paste(source, mask=source.getchannel('A'))
    else:
        rgb = source.convert('RGB')
    content = rgb.resize(tuple(g['content_wh']), Image.Resampling.BICUBIC)
    if arm == 'stock':
        return content
    image = Image.new('RGB', tuple(g['canvas_wh']), PAD_RGB)
    image.paste(content, tuple(g['content_box'][:2]))
    return image
