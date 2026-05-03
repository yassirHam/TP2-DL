import PyPDF2

try:
    reader = PyPDF2.PdfReader('TP2-TDIA2.pdf')
    text = '\n'.join([page.extract_text() for page in reader.pages])
    with open('tp_content.txt', 'w', encoding='utf-8') as f:
        f.write(text)
except Exception as e:
    print(f"Error: {e}")
