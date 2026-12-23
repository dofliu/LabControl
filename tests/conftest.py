import os

# 必須在載入 Qt 之前設定；已指定平台時尊重使用者設定。
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
