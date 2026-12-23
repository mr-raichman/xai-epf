"""What the neural network's library computes on: TensorFlow, with errors of its own."""


def out_of_memory(error: Exception) -> bool:
    """Say whether `error` is that of memory TensorFlow asked for and could not have."""
    import tensorflow as tf

    return isinstance(error, tf.errors.ResourceExhaustedError)
