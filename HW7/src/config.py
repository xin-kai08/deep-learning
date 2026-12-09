"""Model, sequence-length, and training defaults."""

# ============================================================================
# Model & Data
# ============================================================================
# Required pretrained encoder and tokenizer; do not change MODEL_NAME.
MODEL_NAME = "answerdotai/ModernBERT-base"
DOMAINS = ("multi_news", "pubmed", "summscreen")

# Fixed competition weights; keep these values unchanged.
DOMAIN_WEIGHTS = {"multi_news": 0.4, "pubmed": 0.4, "summscreen": 0.2}

# Limits include the special tokens added by the tokenizer.
MAX_SOURCE_LENGTH = 5120
MAX_TARGET_LENGTH = 512

DECODER_LAYERS = 4
NUM_HEADS = 12
DROPOUT = 0.1

# Keep the pretrained encoder fixed while training the decoder.
FREEZE_ENCODER = True


# ============================================================================
# Training & Generation
# ============================================================================
SEED = 2026
EPOCHS = 10
BATCH_SIZE = 4
ACCUMULATION_STEPS = 8

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.001

LOSS_CHUNK_SIZE = 64
GRADIENT_CHECKPOINTING = True

# Select each output token with top-k/top-p sampling.
SAMPLING = True
TOP_K = 50
TOP_P = 0.9
