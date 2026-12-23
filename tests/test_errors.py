import pytest

from labcontrol.core.errors import LabControlError


def test_message_names_block_port_reason_and_fix():
    error = LabControlError("沒有接上訊號", block="增益 1", port="u", fix="連接一個輸出埠")
    assert str(error) == "模組「增益 1」的埠「u」：沒有接上訊號\n修正方式：連接一個輸出埠"


def test_message_without_location():
    assert str(LabControlError("檔案不存在", fix="確認路徑")) == "檔案不存在\n修正方式：確認路徑"


def test_fix_is_required():
    with pytest.raises(ValueError):
        LabControlError("原因", fix=" ")


def test_port_requires_block():
    with pytest.raises(ValueError):
        LabControlError("原因", port="u", fix="修正")
