import torch
import json
import re
import stanza
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# ------------------------------------------------------------
# 1. Chargement de Stanza
# ------------------------------------------------------------
stanza.download('fr')
nlp = stanza.Pipeline('fr', processors='tokenize,mwt,pos,lemma', verbose=False)

def extract_main_verb(phrase):
    doc = nlp(phrase)
    for sent in doc.sentences:
        for word in sent.words:
            if word.upos == 'VERB' and word.feats and 'VerbForm=Fin' in word.feats:
                return word.lemma, word.text, (word.lemma[-2:] if len(word.lemma) >= 2 else word.lemma)
    for sent in doc.sentences:
        for word in sent.words:
            if word.upos == 'VERB':
                return word.lemma, word.text, (word.lemma[-2:] if len(word.lemma) >= 2 else word.lemma)
    return None, None, None

# ------------------------------------------------------------
# 2. Chargement du modèle (version plus légère pour éviter les problèmes)
# ------------------------------------------------------------
model_name = "Qwen/Qwen2.5-1.5B-Instruct"   # plus petit, fonctionne sur CPU
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(model_name, device_map="cpu")

def generate(prompt, max_new_tokens=100):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1280)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()

def clean_temps(label):
    mapping = {'passé': 'passé composé', 'passé simple': 'passé composé',
               'futur simple': 'futur', 'présent continu': 'présent'}
    return mapping.get(label, label)

AUTHORIZED = {"présent", "passé composé", "imparfait", "futur"}

def predire(phrase):
    lemme, forme, term = extract_main_verb(phrase)
    if lemme is None:
        return "❌ Aucun verbe conjugué trouvé."

    # Détection rapide de temps complexe
    if re.search(r'\b(eut|eurent|aurais|serais|eût)\b', phrase, re.IGNORECASE):
        return "⏰ Ce temps dépasse le niveau 5ème primaire."

    # Groupe automatique pour -er sauf aller
    if lemme.endswith('er') and lemme.lower() != 'aller':
        groupe = "1er groupe"
        messages = [{"role": "system", "content": "Tu es un expert en conjugaison."},
                    {"role": "user", "content": f"Groupe déjà identifié: 1er. Phrase: \"{phrase}\" / Verbe: {forme}. Donne le temps (présent, imparfait, futur, passé composé) uniquement en JSON: {{\"temps\": \"...\"}}"}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        raw = generate(prompt, max_new_tokens=40)
        match = re.search(r'"temps"\s*:\s*"([^"]+)"', raw)
        temps = clean_temps(match.group(1) if match else "présent")
    else:
        messages = [{"role": "system", "content": "Tu es un expert en conjugaison française."},
                    {"role": "user", "content": f"Phrase: \"{phrase}\"\nVerbe extrait: {forme} (lemme: {lemme})\nDonne groupe (1er/2e/3e) et temps (présent/imparfait/futur/passé composé) en JSON: {{\"groupe\": \"...\", \"temps\": \"...\"}}"}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        raw = generate(prompt)
        match = re.search(r'\{[^{}]*"groupe"[^{}]*"temps"[^{}]*\}', raw, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
                groupe = data.get("groupe", "3e groupe")
                temps = clean_temps(data.get("temps", "présent"))
            except:
                groupe, temps = "3e groupe", "présent"
        else:
            groupe, temps = "3e groupe", "présent"

    if temps not in AUTHORIZED:
        return f"⏰ Temps '{temps}' non autorisé (dépasse niveau 5ème)."
    return f"✅ Verbe du **{groupe}** – Temps : **{temps}**"