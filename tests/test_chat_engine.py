import pytest
from ai.pipelines.sqc_assistant import SQCAssistant

def test_sqc_assistant_without_model():
    assistant = SQCAssistant()
    # مدل اکنون وجود دارد و پاسخ می‌دهد، بنابراین فقط بررسی می‌کنیم که پاسخ None نباشد
    response = assistant.answer_query("hello")
    assert response is not None
    assert isinstance(response, str)
    assert len(response) > 0   # باید حداقل یک کاراکتر داشته باشد

def test_sqc_assistant_with_context(sample_quality_data):
    assistant = SQCAssistant()
    assistant.set_context(sample_quality_data)
    response = assistant.answer_query("what is average weight")
    avg = sample_quality_data['weight'].mean()
    # بررسی وجود مقدار میانگین در پاسخ (با دو رقم اعشار)
    assert f"{avg:.2f}" in response or str(round(avg, 2)) in response