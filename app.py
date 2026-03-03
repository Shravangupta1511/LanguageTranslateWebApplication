from gettext import translation

from flask import Flask, render_template, request
# Add Model and Tokenizer Library
from transformers import MarianMTModel, MarianTokenizer

app = Flask(__name__)

# TO Select the Model
model_name = "Helsinki-NLP/opus-mt-en-hi"
#To load the Model and Tokenizer
tokenizer = MarianTokenizer.from_pretrained(model_name)
model = MarianMTModel.from_pretrained(model_name)

def translation(text):
    # Tokenize the input text
    inputs = tokenizer(text, return_tensors="pt", padding=True)
    # Generate translation using the model
    translated = model.generate(**inputs)
    # Decode the generated tokens to get the translated text
    translated_text = tokenizer.decode(translated[0], skip_special_tokens=True)
    return translated_text

@app.route('/', methods=['GET', 'POST'])
def index():
    translate_text = ""
    if request.method == 'POST':
        text = request.form['text']
        translate_text = translation(text)
        return translate_text
    return render_template('index.html', translate_text= translate_text)

if __name__ == '__main__':
    app.run(debug=True)