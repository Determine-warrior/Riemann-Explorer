import pandas as pd
import os
import numpy as np

class DataManager:
    """
    v4.2 - Infrastructure for Scaling.
    Handles memory-efficient loading and caching of zero datasets.
    """
    
    @staticmethod
    def load_zeros_in_chunks(file_path, chunk_size=1000):
        """Streaming generator for large datasets."""
        for chunk in pd.read_csv(file_path, chunksize=chunk_size):
            yield chunk['t'].values

    @staticmethod
    def get_windowed_zeros(file_path, t_min, t_max):
        """Efficiently extract a specific window of zeros."""
        # For now, we use pandas filtering. For v5.0 (Millions of zeros), 
        # we would use binary search on a memory-mapped file.
        df = pd.read_csv(file_path)
        mask = (df['t'] >= t_min) & (df['t'] <= t_max)
        return df[mask]['t'].values

    @staticmethod
    def cache_unfolded_data(zeros, cache_path):
        """Save unfolded zeros to disk to avoid re-computation."""
        np.save(cache_path, zeros)

    @staticmethod
    def load_cached_data(cache_path):
        return np.load(cache_path)
