; Builds the Segue installer, or with -DPATCH a small update for an existing installation.
; Needs: VERSION, NUMERIC, STAGE (folder prepared by build.sh), OUT
Unicode true
!include MUI2.nsh
!include FileFunc.nsh
!include LogicLib.nsh
!include x64.nsh

Name "Segue"
OutFile "${OUT}"
RequestExecutionLevel user
InstallDir "$LOCALAPPDATA\Programs\Segue"
InstallDirRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\Segue" "InstallLocation"
SetCompressor /SOLID lzma
ShowInstDetails show
Var Updating ; 1 when Segue itself started this with /UPDATE: ask nothing, and open Segue at the end
!define KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\Segue"
VIProductVersion "${NUMERIC}"
VIAddVersionKey "ProductName" "Segue"
VIAddVersionKey "FileDescription" "Segue Setup"
VIAddVersionKey "FileVersion" "${VERSION}"
VIAddVersionKey "ProductVersion" "${VERSION}"
VIAddVersionKey "LegalCopyright" ""

!define MUI_ICON "${STAGE}\Segue.ico"
!define MUI_UNICON "${STAGE}\Segue.ico"
!define MUI_WELCOMEFINISHPAGE_BITMAP "${STAGE}\side.bmp"
!define MUI_UNWELCOMEFINISHPAGE_BITMAP "${STAGE}\side.bmp"
!define MUI_ABORTWARNING
BrandingText "Segue ${VERSION}"
!define MUI_WELCOMEPAGE_TITLE "Segue ${VERSION}"
!ifdef PATCH
  !define MUI_WELCOMEPAGE_TEXT "This updates Segue to ${VERSION}. Your settings are kept.$\r$\n$\r$\nClose Segue before you continue. If this PC has an NVIDIA graphics card that Segue could not use so far, this also downloads support for it (a few GB)."
!else
  !define MUI_WELCOMEPAGE_TEXT "Segue mixes one song into the next while you listen to Apple Music.$\r$\n$\r$\nSetup downloads the AI packages it needs: about 250 MB, or a few GB if this PC has an NVIDIA graphics card. If Segue is already installed, it is updated and your settings are kept."
!endif
!define MUI_FINISHPAGE_NOAUTOCLOSE
!define MUI_FINISHPAGE_RUN "$INSTDIR\Segue.exe"
!define MUI_FINISHPAGE_RUN_TEXT "Open Segue"
!ifndef PATCH
  !define MUI_FINISHPAGE_SHOWREADME ""
  !define MUI_FINISHPAGE_SHOWREADME_TEXT "Add a desktop shortcut"
  !define MUI_FINISHPAGE_SHOWREADME_NOTCHECKED
  !define MUI_FINISHPAGE_SHOWREADME_FUNCTION DesktopShortcut
  !define MUI_FINISHPAGE_LINK "Get VB-CABLE, the free virtual sound device Segue needs"
  !define MUI_FINISHPAGE_LINK_LOCATION "https://vb-audio.com/Cable/"
!endif

!define MUI_PAGE_CUSTOMFUNCTION_PRE SkipWhenUpdating
!insertmacro MUI_PAGE_WELCOME
!ifndef PATCH
  !define MUI_PAGE_CUSTOMFUNCTION_PRE SkipWhenUpdating
  !define MUI_PAGE_CUSTOMFUNCTION_LEAVE CheckFolder
  !insertmacro MUI_PAGE_DIRECTORY
!endif
!insertmacro MUI_PAGE_INSTFILES
!define MUI_PAGE_CUSTOMFUNCTION_PRE SkipWhenUpdating
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"

; Python files cannot be replaced while the app runs. The app holds this mutex while it is open.
!macro WaitForExit un
Function ${un}WaitForExit
  StrCpy $1 0
  again:
  System::Call 'kernel32::OpenMutexW(i 0x100000, i 0, w "Local\SegueApp") p .r0'
  ${If} $0 P<> 0
    System::Call 'kernel32::CloseHandle(p r0)'
    ${If} $Updating = 1 ; Segue is on its way out. Give it 30 seconds before asking
    ${AndIf} $1 < 120
      IntOp $1 $1 + 1
      Sleep 250
      Goto again
    ${EndIf}
    MessageBox MB_RETRYCANCEL|MB_ICONEXCLAMATION "Segue is open. Close it, then choose Retry." /SD IDCANCEL IDRETRY again
    SetErrorLevel 3
    Quit
  ${EndIf}
FunctionEnd
!macroend
!insertmacro WaitForExit ""
!insertmacro WaitForExit "un."

Function SkipWhenUpdating
  ${If} $Updating = 1
    Abort
  ${EndIf}
FunctionEnd

; Whether or not the update worked: if it did not, the old version is still there.
Function OpenAfterUpdate
  ${If} $Updating = 1
  ${AndIf} ${FileExists} "$INSTDIR\Segue.exe"
    SetOutPath "$INSTDIR"
    Exec '"$INSTDIR\Segue.exe"'
  ${EndIf}
FunctionEnd

Function .onInstSuccess
  Call OpenAfterUpdate
FunctionEnd

Function .onInstFailed
  Call OpenAfterUpdate
FunctionEnd

Function .onInit
  ${GetParameters} $0
  ClearErrors
  ${GetOptions} $0 "/UPDATE" $1
  ${IfNot} ${Errors}
    StrCpy $Updating 1
  ${EndIf}
  ${IfNot} ${RunningX64}
    MessageBox MB_ICONSTOP "Segue needs 64-bit Windows." /SD IDOK
    Quit
  ${EndIf}
  !ifdef PATCH
    ${IfNot} ${FileExists} "$INSTDIR\python\segue-packages.txt"
      MessageBox MB_ICONSTOP "This is a small update for an installed Segue, and none was found. Use the full Segue Setup instead." /SD IDOK
      SetErrorLevel 4
      Quit
    ${EndIf}
  !endif
FunctionEnd

; Uninstalling deletes folders such as "python" inside the chosen folder, so never share one.
Function CheckFolder
  ${DirState} "$INSTDIR" $0
  ${If} $0 = 1
  ${AndIfNot} ${FileExists} "$INSTDIR\Uninstall.exe"
    MessageBox MB_ICONEXCLAMATION "That folder already has other files in it. Choose an empty or new folder." /SD IDOK
    SetErrorLevel 5
    Abort
  ${EndIf}
FunctionEnd

Function DesktopShortcut
  CreateShortcut "$DESKTOP\Segue.lnk" "$INSTDIR\Segue.exe"
FunctionEnd

Section "Segue"
  !ifndef PATCH
    AddSize 850000 ; downloaded packages, without graphics card support
  !endif
  Call CheckFolder
  Call WaitForExit
  SetOverwrite on
  SetOutPath "$INSTDIR"
  ; First of all make sure that whatever happens next can be undone from Installed apps.
  WriteUninstaller "$INSTDIR\Uninstall.exe"
  File "${STAGE}\Segue.ico"
  WriteRegStr HKCU "${KEY}" "DisplayName" "Segue"
  WriteRegStr HKCU "${KEY}" "DisplayIcon" "$INSTDIR\Segue.ico"
  WriteRegStr HKCU "${KEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${KEY}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
  WriteRegStr HKCU "${KEY}" "QuietUninstallString" '"$INSTDIR\Uninstall.exe" /S'
  WriteRegDWORD HKCU "${KEY}" "NoModify" 1
  WriteRegDWORD HKCU "${KEY}" "NoRepair" 1

  !ifndef PATCH
    DetailPrint "Installing Python..."
    SetDetailsPrint none
    SetOutPath "$INSTDIR\python"
    File /r "${STAGE}\python\*.*"
    SetOutPath "$INSTDIR\uv"
    File "${STAGE}\uv.exe"
    SetOutPath "$INSTDIR\models"
    File "${STAGE}\models\*.*"
    SetDetailsPrint both
  !endif

  ; Packages before the app: if this fails during an update, the old version still works.
  SetOutPath "$INSTDIR\setup"
  File "${STAGE}\setup\*.*"
  nsExec::ExecToLog '"$INSTDIR\python\python.exe" -E -s "$INSTDIR\setup\packages.py"'
  Pop $0
  ${If} $0 != 0
    MessageBox MB_ICONSTOP "The packages could not be downloaded, so Segue was not installed or updated.$\r$\n$\r$\nCheck the internet connection (a work network may block it) and run this again. The list behind this message shows what went wrong." /SD IDOK
    SetErrorLevel 2
    Abort "Packages could not be installed."
  ${EndIf}

  RMDir /r "$INSTDIR\segue"
  SetOutPath "$INSTDIR\segue"
  File "${STAGE}\segue\*.py"
  SetOutPath "$INSTDIR"
  File "${STAGE}\Segue.pyw"
  File "${STAGE}\Segue.exe"
  CreateDirectory "$SMPROGRAMS\Segue"
  CreateShortcut "$SMPROGRAMS\Segue\Segue.lnk" "$INSTDIR\Segue.exe"
  CreateShortcut "$SMPROGRAMS\Segue\Check Segue setup.lnk" "$INSTDIR\python\python.exe" '-E -s "$INSTDIR\Segue.pyw" check' "$INSTDIR\Segue.ico"
  WriteRegStr HKCU "${KEY}" "DisplayVersion" "${VERSION}"
  !ifndef PATCH ; an update hardly changes the size, and measuring it can take minutes
    ${GetSize} "$INSTDIR" "/S=0K" $0 $1 $2
    IntFmt $0 "0x%08X" $0
    WriteRegDWORD HKCU "${KEY}" "EstimatedSize" "$0"
  !endif
  ${If} $Updating = 1
    SetAutoClose true
  ${EndIf}
SectionEnd

Function un.onInit
  Call un.WaitForExit
FunctionEnd

Section "Uninstall"
  MessageBox MB_YESNO|MB_DEFBUTTON2 "Also delete your settings, the log and the downloaded vocal model?$\r$\n$\r$\nChoose No if you plan to install Segue again." /SD IDNO IDNO keep
    RMDir /r "$APPDATA\Segue"
    RMDir /r "$LOCALAPPDATA\Segue"
  keep:
  RMDir /r "$INSTDIR\python"
  RMDir /r "$INSTDIR\uv"
  RMDir /r "$INSTDIR\cache"
  RMDir /r "$INSTDIR\models"
  RMDir /r "$INSTDIR\setup"
  RMDir /r "$INSTDIR\segue"
  Delete "$INSTDIR\Segue.pyw"
  Delete "$INSTDIR\Segue.exe"
  Delete "$INSTDIR\Segue.ico"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR"
  Delete "$SMPROGRAMS\Segue\Segue.lnk"
  Delete "$SMPROGRAMS\Segue\Check Segue setup.lnk"
  RMDir "$SMPROGRAMS\Segue"
  Delete "$DESKTOP\Segue.lnk"
  DeleteRegKey HKCU "${KEY}"
SectionEnd
