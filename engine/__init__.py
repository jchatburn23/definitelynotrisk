"""The rules engine: pure Python plus numpy, and nothing else.

Training, tests and the web page all use this same code (CLAUDE.md ground
rules 1 and 2), so it must run in the browser through Pyodide. Never import
anything here except the standard library and numpy.
"""
