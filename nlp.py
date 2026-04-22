import requests
from config import HF_API_KEY

API = "https://router.huggingface.co/hf-inference/models/facebook/bart-large-mnli"
HEAD = {"Authorization":f"Bearer {HF_API_KEY}"}
TOPICS = ["Sports","Technology","Business","Health","Politics"]

def classify(text):
    res = requests.post(API, headers = HEAD, json = {
        "inputs":text,
        "parameters":{"candidate_labels":TOPICS}
    })
    return res.json()

def main():
    print("Type a headline (or exit): \n")
    while True:
        text = input(">> ")
        if text.lower() == "exit":
            break
        try:
            predict = classify(text)
            best = max(predict, key = lambda x:x["score"])
            print(f"\nTopic: {best["label"]}({round(best["score"]*100, 1)}%)")
        except Exception as e:
            print("Error",e)
    
main()