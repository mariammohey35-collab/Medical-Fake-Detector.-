# EXPERIMENTAL SETTINGS
# These values are our design choices, NOT formulas from the lectures.
# They are starting guesses and must be tested on sample images.

# Image preparation
MEDIAN_SIZE = 3
GAUSSIAN_SIZE = 3
CANNY_LOW = 50
CANNY_HIGH = 150

# Blocks
BLOCK_SIZE = 32
MIN_BLOCKS_PER_SIDE = 3

# "Not Checked" rules
BACKGROUND_MEAN_LIMIT = 10
EDGE_FRACTION_LIMIT = 0.15

# Neighbor comparison
SIMILAR_MEAN_LIMIT = 15
MIN_SIMILAR_NEIGHBORS = 3
RATIO_LIMIT = 3

# Final result
MIN_FLAGGED_BLOCKS = 2
MIN_CHECKED_FRACTION = 0.25