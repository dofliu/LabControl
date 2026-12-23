"""讓 ``python -m labcontrol`` 等同於 ``labcontrol`` 指令。"""

from labcontrol.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
