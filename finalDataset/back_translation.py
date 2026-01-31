!pip install deep_translator
import json
import time
from deep_translator import GoogleTranslator

with open("train.json") as t: 
  data = json.load(t)

def back_translate(text, pivot_lang='fr'):
    try:
        translator_to_pivot = GoogleTranslator(source='en', target=pivot_lang)
        pivot_text = translator_to_pivot.translate(text)
        
        translator_to_en = GoogleTranslator(source=pivot_lang, target='en')
        back_translated_text = translator_to_en.translate(pivot_text)
        
        return back_translated_text
    except Exception as e:
        print(f"Error translating: {e}")
        return text

fields_to_translate = ["precontext", "ending", "sentence", "judged_meaning"]

augmented_data = {}

print("Starting Back Translation...")

for key, item in data.items():
    new_item = item.copy()
    
    new_item['sample_id'] = f"{item.get('sample_id', key)}"
    
    for field in fields_to_translate:
        original_text = item.get(field, "")
        if original_text:
            new_text = back_translate(original_text, pivot_lang='fr') 
            new_item[field] = new_text
            
            print(f"\nOriginal ({field}): {original_text}")
            print(f"Augmented ({field}): {new_text}")

    augmented_data[key] = new_item
    
    # Sleep to avoid hitting API rate limits
    time.sleep(0.1) 

with open('augmented_dataset.json', 'w') as f:
    json.dump(augmented_data, f, indent=4)
