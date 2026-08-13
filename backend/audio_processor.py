"""
audio_processor.py
------------------
Handles the accumulation of raw Float32 PCM audio chunks from the client,
maintaining a rolling buffer of the last N seconds of audio, and writing
the buffer to temporary WAV files for feature extraction.
"""

import os
import tempfile
import numpy as np
import soundfile as sf

class AudioProcessor:
    def __init__(self, max_seconds: float = 3.0):
        self.max_seconds = max_seconds
        self.buffer = np.array([], dtype=np.float32)

    def append_chunk(self, chunk: np.ndarray):
        """
        Append a new chunk of Float32 PCM audio.
        """
        if len(chunk) > 0:
            self.buffer = np.concatenate((self.buffer, chunk))

    def get_window(self, sample_rate: int) -> np.ndarray:
        """
        Restrict the buffer to the maximum duration window.
        """
        max_samples = int(self.max_seconds * sample_rate)
        if len(self.buffer) > max_samples:
            self.buffer = self.buffer[-max_samples:]
        return self.buffer

    def has_minimum_audio(self, sample_rate: int, min_seconds: float = 1.0) -> bool:
        """
        Verify if we have accumulated enough audio samples.
        """
        return len(self.buffer) >= int(min_seconds * sample_rate)

    def save_to_temp_wav(self, sample_rate: int) -> str:
        """
        Save the current buffer window to a temporary WAV file.
        The caller is responsible for deleting this file.
        """
        # Get the current window
        active_window = self.get_window(sample_rate)
        
        fd, temp_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)  # Close the file descriptor so soundfile can write to the path safely
        
        sf.write(temp_path, active_window, sample_rate)
        return temp_path

    def clear(self):
        """
        Reset the audio buffer.
        """
        self.buffer = np.array([], dtype=np.float32)
