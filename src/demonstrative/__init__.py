# Demonstration helpers (plots, live microphone tools).
#
# Nothing is imported eagerly: ``live_sound_visualizer`` and ``live_denoise`` need the
# optional ``sounddevice`` package. Import the submodule you need, e.g.
#     from src.demonstrative.data_visualization import plot_spectrogram_comparison

__all__ = ['data_visualization', 'live_sound_visualizer', 'live_denoise']
