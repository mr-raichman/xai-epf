"""Keras and LightGBM find no memory for a fit, each in its words."""

import multiprocessing
import os
from unittest import mock

if multiprocessing.current_process().name != "MainProcess":
    # As the study has it before Keras loads.
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "1"
    import keras
    import lightgbm
    import tensorflow as tf
    from lightgbm.basic import LightGBMError

    mock.patch.object(
        keras.Model,
        "fit",
        side_effect=tf.errors.ResourceExhaustedError(None, None, "no memory"),
    ).start()
    mock.patch.object(
        lightgbm.LGBMRegressor, "fit", side_effect=LightGBMError("std::bad_alloc")
    ).start()
