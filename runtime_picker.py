"""Local desktop only. Never accept a program path supplied by an HTTP client."""

import json
import sys


def pick_windows():
    # Windows embedded Python often has no Tk. Use the system dialog in a helper process.
    import ctypes as c
    from ctypes import wintypes as w

    class OpenFileName(c.Structure):
        _fields_ = [
            ("lStructSize", w.DWORD), ("hwndOwner", w.HWND), ("hInstance", w.HINSTANCE),
            ("lpstrFilter", w.LPCWSTR), ("lpstrCustomFilter", w.LPWSTR),
            ("nMaxCustFilter", w.DWORD), ("nFilterIndex", w.DWORD),
            ("lpstrFile", w.LPWSTR), ("nMaxFile", w.DWORD),
            ("lpstrFileTitle", w.LPWSTR), ("nMaxFileTitle", w.DWORD),
            ("lpstrInitialDir", w.LPCWSTR), ("lpstrTitle", w.LPCWSTR),
            ("Flags", w.DWORD), ("nFileOffset", w.WORD), ("nFileExtension", w.WORD),
            ("lpstrDefExt", w.LPCWSTR), ("lCustData", w.LPARAM), ("lpfnHook", w.LPVOID),
            ("lpTemplateName", w.LPCWSTR), ("pvReserved", w.LPVOID),
            ("dwReserved", w.DWORD), ("FlagsEx", w.DWORD),
        ]

    buffer = c.create_unicode_buffer(32768)
    dialog = OpenFileName(lStructSize=c.sizeof(OpenFileName), nMaxFile=len(buffer),
                          lpstrFilter="Tela (tela.exe)\0tela.exe\0\0", nFilterIndex=1,
                          lpstrTitle="Mie-Tela | Choose bin/tela.exe", Flags=0x1000 | 0x800 | 0x8)
    dialog.lpstrFile = c.cast(buffer, w.LPWSTR)
    if not c.windll.comdlg32.GetOpenFileNameW(c.byref(dialog)):
        if error := c.windll.comdlg32.CommDlgExtendedError():
            raise OSError(f"Windows file picker error {error}")
        return None
    message = f"Run this program and its libraries now and on future ComfyUI runs?\n\n{buffer.value}\n\nOnly accept trusted builds."
    if c.windll.user32.MessageBoxW(None, message, "Mie-Tela", 0x124) == 6:
        return buffer.value


def pick_linux():
    import tkinter as tk
    from tkinter import filedialog, messagebox

    root = tk.Tk()
    root.withdraw()
    try:
        path = filedialog.askopenfilename(title="Mie-Tela | Choose bin/tela", filetypes=[("Tela", "tela")])
        if path and messagebox.askyesno("Mie-Tela", f"Run this program and its libraries now and on future "
                                        f"ComfyUI runs?\n\n{path}\n\nOnly accept trusted builds.", default="no"):
            return path
    finally:
        root.destroy()


if __name__ == "__main__":
    print(json.dumps(pick_windows() if sys.platform == "win32" else pick_linux()))
