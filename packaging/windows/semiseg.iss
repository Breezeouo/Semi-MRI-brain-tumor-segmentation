; Inno Setup script: per-user install (no administrator rights needed).
;   iscc /DMyAppVersion=0.1.0 packaging\windows\semiseg.iss     (after pyinstaller has produced dist\SemiSeg)
#ifndef MyAppVersion
  #define MyAppVersion "0.1.0"
#endif
; Folder made by pyinstaller. CI passes a short drive path (/DAppSource=S:\SemiSeg) because the frozen torch and
; nnunetv2 files are up to 140 characters deep, which exceeds the Windows 260-character path limit under a long checkout path.
#ifndef AppSource
  #define AppSource "..\..\dist\SemiSeg"
#endif
[Setup]
AppId={{6F1C2A57-3E0B-4D8B-9C1E-5E7A2B0C9D41}
AppName=SemiSeg
AppVersion={#MyAppVersion}
AppPublisher=SemiSeg
DefaultDirName={localappdata}\Programs\SemiSeg
DefaultGroupName=SemiSeg
PrivilegesRequired=lowest
OutputDir=..\..\dist
OutputBaseFilename=SemiSeg-Setup-{#MyAppVersion}-windows-x64
Compression=lzma2/max
SolidCompression=yes
ArchitecturesInstallIn64BitMode=x64compatible
DisableProgramGroupPage=yes

[Languages]
; ChineseTraditional.isl is an unofficial translation that Inno Setup does not install; it is kept next to this script
; (from jrsoftware/issrc tag is-6_7_1, Files/Languages/Unofficial).
Name: "chinesetraditional"; MessagesFile: "ChineseTraditional.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "{#AppSource}\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Dirs]
Name: "{app}\models"

[Icons]
Name: "{group}\SemiSeg"; Filename: "{app}\SemiSeg.exe"
Name: "{autodesktop}\SemiSeg"; Filename: "{app}\SemiSeg.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\SemiSeg.exe"; Description: "{cm:LaunchProgram,SemiSeg}"; Flags: nowait postinstall skipifsilent
