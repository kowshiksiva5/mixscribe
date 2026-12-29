"""mixscribe finder: "Transcribe" in Finder's right-click menu (Quick Actions), for recordings, videos and folders of them. A run started there
opens the finished page by itself; what it printed is in LOG."""
import plistlib
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

NAME = "Transcribe"
MENU = Path.home() / "Library/Services" / f"{NAME}.workflow"
LOG = Path.home() / "Library/Logs/mixscribe.log"
TAKES = ["public.audio", "public.movie", "public.folder"]
FILES = "com.apple.Automator.fileSystemObject"


def tell(title: str, text: str) -> None:
    """A macOS notification. Without one the run goes on all the same."""
    script = 'on run said\ndisplay notification (item 2 of said) with title (item 1 of said)\nend run'
    subprocess.run(["/usr/bin/osascript", "-e", script, title, text], capture_output=True)


def install() -> Path:
    """Writes the menu entry, in place of an earlier one."""
    command = [sys.executable, "-m", "mixscribe.cli", "--open"]
    script = (f"export PATH={shlex.quote(str(Path(shutil.which('ffmpeg') or '/opt/homebrew/bin/ffmpeg').parent))}:$PATH PYTHONSAFEPATH=1\n"
              f'{shlex.join(command)} -- "$@" >> {shlex.quote(str(LOG))} 2>&1\n')
    step = {"ActionBundlePath": "/System/Library/Automator/Run Shell Script.action", "ActionName": "Run Shell Script", "BundleIdentifier": "com.apple.RunShellScript",
            "Class Name": "RunShellScriptAction", "AMActionVersion": "2.0.3", "CFBundleVersion": "2.0.3", "AMApplication": ["Automator"], "Category": ["AMCategoryUtilities"],
            "AMAccepts": {"Container": "List", "Optional": True, "Types": ["com.apple.cocoa.string"]}, "AMProvides": {"Container": "List", "Types": ["com.apple.cocoa.string"]},
            "AMParameterProperties": {name: {} for name in ("COMMAND_STRING", "CheckedForUserDefaultShell", "inputMethod", "shell", "source")},
            "ActionParameters": {"COMMAND_STRING": script, "CheckedForUserDefaultShell": True, "inputMethod": 1, "shell": "/bin/zsh", "source": ""},
            "UUID": "5F0D8E62-6B1C-4C35-9D53-0B6E5A7C1D01", "InputUUID": "5F0D8E62-6B1C-4C35-9D53-0B6E5A7C1D02", "OutputUUID": "5F0D8E62-6B1C-4C35-9D53-0B6E5A7C1D03"}
    finder = {"applicationBundleID": "com.apple.finder", "applicationPath": "/System/Library/CoreServices/Finder.app"}
    flow = {"AMApplicationBuild": "523", "AMApplicationVersion": "2.10", "AMDocumentVersion": "2", "connectors": {}, "actions": [{"action": step, "isViewVisible": 1}],
            "workflowMetaData": {**finder, "serviceApplicationBundleID": finder["applicationBundleID"], "serviceApplicationPath": finder["applicationPath"], "inputTypeIdentifier": FILES,
                                 "serviceInputTypeIdentifier": FILES, "outputTypeIdentifier": "com.apple.Automator.nothing", "serviceOutputTypeIdentifier": "com.apple.Automator.nothing",
                                 "workflowTypeIdentifier": "com.apple.Automator.servicesMenu", "presentationMode": 15, "processesInput": False, "serviceProcessesInput": False,
                                 "useAutomaticInputType": False, "systemImageName": "NSActionTemplate"}}
    entry = {"NSServices": [{"NSMenuItem": {"default": NAME}, "NSMessage": "runWorkflowAsService", "NSIconName": "NSActionTemplate", "NSBackgroundColorName": "background",
                             "NSRequiredContext": {"NSApplicationIdentifier": "com.apple.finder"}, "NSSendFileTypes": TAKES}]}
    inside = MENU / "Contents"
    inside.mkdir(parents=True, exist_ok=True)
    (inside / "document.wflow").write_bytes(plistlib.dumps(flow))
    (inside / "Info.plist").write_bytes(plistlib.dumps(entry))
    subprocess.run(["/System/Library/CoreServices/pbs", "-update"], capture_output=True)  # the menu is read anew
    return MENU
