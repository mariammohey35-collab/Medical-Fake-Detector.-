import numpy as np
import settings
import image_processing


def get_block_stats(gray, residual):
    size = settings.BLOCK_SIZE
    rows = gray.shape[0] // size
    cols = gray.shape[1] // size
    blocks = []

    for row in range(rows):
        block_row = []
        for col in range(cols):
            y = row * size
            x = col * size
            gray_block = gray[y:y + size, x:x + size]
            residual_block = residual[y:y + size, x:x + size]

            info = {
                "mean": np.mean(gray_block),
                "variance": np.var(residual_block)
            }
            block_row.append(info)
        blocks.append(block_row)

    return blocks

def mark_not_checked(blocks, edges):
    size = settings.BLOCK_SIZE

    for row in range(len(blocks)):
        for col in range(len(blocks[0])):
            y = row * size
            x = col * size
            edge_block = edges[y:y + size, x:x + size]
            edge_fraction = np.count_nonzero(edge_block) / edge_block.size

            info = blocks[row][col]
            info["edge_fraction"] = edge_fraction

            if info["mean"] < settings.BACKGROUND_MEAN_LIMIT:
                info["status"] = "background"
            elif edge_fraction > settings.EDGE_FRACTION_LIMIT:
                info["status"] = "edge-heavy"
            else:
                info["status"] = "check"


def compare_with_neighbors(blocks):
    rows = len(blocks)
    cols = len(blocks[0])

    for row in range(rows):
        for col in range(cols):
            info = blocks[row][col]
            info["result"] = "not checked"
            if info["status"] != "check":
                continue

            values = []
            for r in range(row - 1, row + 2):
                for c in range(col - 1, col + 2):
                    if r == row and c == col:
                        continue
                    if r < 0 or r >= rows or c < 0 or c >= cols:
                        continue

                    other = blocks[r][c]
                    difference = abs(info["mean"] - other["mean"])
                    if other["status"] == "check" and difference <= settings.SIMILAR_MEAN_LIMIT:
                        values.append(other["variance"])

            if len(values) < settings.MIN_SIMILAR_NEIGHBORS:
                continue

            reference = np.median(values)
            ratio = (info["variance"] + 1) / (reference + 1)
            info["ratio"] = ratio

            if ratio > settings.RATIO_LIMIT or ratio < 1 / settings.RATIO_LIMIT:
                info["result"] = "suspicious"
            else:
                info["result"] = "no signs"

def analyze(path):
    image = image_processing.load_image(path)
    if image is None:
        return {"label": "Cannot Analyze", "reason": "The image could not be loaded."}

    gray = image_processing.convert_to_gray(image)
    smallest = settings.BLOCK_SIZE * settings.MIN_BLOCKS_PER_SIDE
    if gray.shape[0] < smallest or gray.shape[1] < smallest:
        return {"label": "Cannot Analyze", "reason": "The image is too small."}

    filtered = image_processing.apply_median(gray)
    residual = image_processing.get_residual(gray, filtered)
    edges = image_processing.get_edges(gray)

    blocks = get_block_stats(gray, residual)
    mark_not_checked(blocks, edges)
    compare_with_neighbors(blocks)

    flagged = 0
    checked = 0
    total = 0
    for block_row in blocks:
        for info in block_row:
            total = total + 1
            if info["result"] != "not checked":
                checked = checked + 1
            if info["result"] == "suspicious":
                flagged = flagged + 1

    coverage = checked * settings.BLOCK_SIZE * settings.BLOCK_SIZE / gray.size

    if coverage < settings.MIN_CHECKED_FRACTION:
        label = "Cannot Analyze"
        reason = "Too little of the image could be checked."
    elif flagged >= settings.MIN_FLAGGED_BLOCKS:
        label = "Possibly Fake"
        reason = "Suspicious inconsistencies were detected."
    else:
        label = "No Suspicious Signs Found"
        reason = "No suspicious inconsistencies were detected in the checked areas."

    return {"label": label, "reason": reason, "flagged": flagged,
            "checked": checked, "total": total, "coverage": coverage,
            "image": image, "blocks": blocks}