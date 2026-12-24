/* Segue.exe: hosts the bundled Python, so that Windows shows the app as Segue. */
#define UNICODE
#include <windows.h>
#include <shellapi.h>
#include <wchar.h>
#include <stdlib.h>

static int fail(const wchar_t *text) {
    MessageBoxW(NULL, text, L"Segue", MB_ICONERROR);
    return 1;
}

int WINAPI WinMain(HINSTANCE a, HINSTANCE b, LPSTR c, int d) {
    static wchar_t root[4096], home[4200], dll[4300], script[4200];
    DWORD n = GetModuleFileNameW(NULL, root, 4096);
    if (n == 0 || n >= 4096) return fail(L"Segue is in a folder whose name is too long.");
    *wcsrchr(root, L'\\') = 0;
    swprintf(home, 4200, L"%ls\\python", root);
    swprintf(dll, 4300, L"%ls\\python312.dll", home);
    swprintf(script, 4200, L"%ls\\Segue.pyw", root);
    SetDllDirectoryW(home);
    HMODULE py = LoadLibraryExW(dll, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!py) return fail(L"Some of Segue's files are missing. Run the Segue installer again.");
    void (*set_home)(const wchar_t *) = (void *)GetProcAddress(py, "Py_SetPythonHome");
    int (*py_main)(int, wchar_t **) = (void *)GetProcAddress(py, "Py_Main");
    if (!set_home || !py_main) return fail(L"Segue's files are damaged. Run the installer again.");
    /* Python refuses to start when it inherits broken standard streams, which depends on how the
       app was opened. A window needs none, so point all three at the null device. */
    HMODULE crt = LoadLibraryW(L"ucrtbase.dll");
    int (*crt_open)(const char *, int, ...) = crt ? (void *)GetProcAddress(crt, "_open") : NULL;
    int (*crt_dup2)(int, int) = crt ? (void *)GetProcAddress(crt, "_dup2") : NULL;
    if (crt_open && crt_dup2) {
        int nul = crt_open("NUL", 2 /* read and write */);
        for (int fd = 0; nul >= 0 && fd < 3; fd++)
            if (fd != nul) crt_dup2(nul, fd);
    }
    set_home(home);
    int argc;
    wchar_t **argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    wchar_t **args = calloc(argc + 7, sizeof *args);
    int k = 0;
    args[k++] = argv[0];
    args[k++] = L"-E"; /* ignore PYTHON* variables and packages from any other Python */
    args[k++] = L"-s";
    args[k++] = L"-X";
    args[k++] = L"utf8";
    args[k++] = script;
    for (int i = 1; i < argc; i++) args[k++] = argv[i];
    int code = py_main(k, args);
    if (code) fail(L"Segue stopped because of a problem. Details are in segue.log, in "
                   L"%APPDATA%\\Segue.");
    return code;
}
