; Inno Setup Script for CityDino3D Windows x64 Installer
; Produces: dist\CityDino3D_Win_x64_Setup.exe
;
; Architecture:
;   - Installs app binaries into `{autopf}\CityDino3D\versions\v{#MyAppVersion}\`
;     so future A/B updates never corrupt the running version;
;   - Customer data, models, checkpoints, and logs live strictly in `%LOCALAPPDATA%\CityDino3D\`
;     and are NEVER deleted or overwritten during upgrades.

#ifndef MyAppVersion
  #define MyAppVersion "0.9.0-beta"
#endif

#define MyAppName "CityDino3D"
#define MyAppPublisher "CityDino3D Team"
#define MyAppExeName "CityDino3D.exe"

[Setup]
AppId={{8D6E4A21-9B10-4D3E-8E77-C1D3D5002810}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern
OutputDir=..\dist
OutputBaseFilename=CityDino3D_Win_x64_v{#MyAppVersion}_Setup
PrivilegesRequired=lowest

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional icons:"

[Files]
Source: "..\dist\CityDino3D\*"; DestDir: "{app}\versions\v{#MyAppVersion}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\versions\v{#MyAppVersion}\{#MyAppExeName}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\versions\v{#MyAppVersion}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\versions\v{#MyAppVersion}\{#MyAppExeName}"; Description: "Launch {#MyAppName}"; Flags: nowait postinstall skipifsilent

[Code]
procedure CurStepChanged(CurStep: TSetupStep);
var
  JsonPath: String;
begin
  if CurStep = ssPostInstall then
  begin
    JsonPath := ExpandConstant('{app}\current.json');
    SaveStringToFile(JsonPath, '{"version": "{#MyAppVersion}"}', False);
  end;
end;
