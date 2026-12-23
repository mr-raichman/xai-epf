"""How the Windows console is asked to act on the cursor's codes."""


def enabled_codes() -> bool:
    """Make the Windows console of the standard error act on the cursor's codes.

    Say whether it does.
    """
    import ctypes

    kernel32 = ctypes.windll.kernel32
    # STD_ERROR_HANDLE, the standard error.
    handle = kernel32.GetStdHandle(-12)
    mode = ctypes.c_uint32()
    if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
        return False
    # ENABLE_VIRTUAL_TERMINAL_PROCESSING; zero means that the console does not support
    # it.
    return bool(kernel32.SetConsoleMode(handle, mode.value | 0x0004))
