import nltk
from nltk.corpus import wordnet
import pandas as pd
import re

# Download necessario per WordNet
nltk.download('wordnet')
nltk.download('omw-1.4')

def generate_homonym_dataset(num_words=50):
    dataset = []
    words_found = 0
    sample_id_counter = 1
    group_id_counter = 1
    
    all_lemmas = list(wordnet.all_lemma_names(pos='n'))
    
    for word in all_lemmas:
        if words_found >= num_words:
            break
            
        synsets = wordnet.synsets(word, pos='n')
        word_clean = word.replace('_', ' ')
        pattern = rf"\b{re.escape(word_clean)}\b"
        
        valid_pairs = []
        
        for s in synsets:
            examples = s.examples()
            if not examples:
                continue
            
            matching_ex = next((ex for ex in examples if re.search(pattern, ex, re.IGNORECASE)), None)
            
            if matching_ex:
                valid_pairs.append((s.definition(), matching_ex))
        
        if len(valid_pairs) < 2:
            continue

        def_a, ex_a = valid_pairs[0]
        def_b, ex_b = valid_pairs[1]
        
        if not ex_a or not ex_b:
            continue
        
        combinations = [
            (def_a, ex_a, 4), # Match A
            (def_a, ex_b, 2), # Mismatch A-B
            (def_b, ex_a, 2), # Mismatch B-A
            (def_b, ex_b, 4)  # Match B
        ]
        
        for definition, example, score in combinations:
            dataset.append({
                "homonym": word_clean,
                "judged_meaning": definition,
                "precontext": "",
                "sentence": "",
                "choices": [score, score, score, score, score],
                "average": score,
                "stdev": 0,
                "nonsensical": [False, False, False, False, False],
                "ending": example,
                "sample_id": sample_id_counter,
                "example_sentence": "",
                "group_id": group_id_counter,
            })
            sample_id_counter += 1
            
        group_id_counter += 1
        words_found += 1
        
    return pd.DataFrame(dataset)

df = generate_homonym_dataset(num_words=1000)

df.to_json("pretrain_distant_009.json",orient='index',indent=4)