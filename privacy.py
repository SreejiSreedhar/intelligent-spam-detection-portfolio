"""Reduce retention of contact details; not a complete anonymisation system."""
import re
import unicodedata

def sanitize(text):
    text = unicodedata.normalize('NFKC', text).casefold()
    text = re.sub(r'\b[\w.+%\-]+@[\w.\-]+\.[a-z]{2,}\b', ' emailtoken ', text)
    text = re.sub(r'(?:https?://|www\.)\S+|\b[\w-]+(?:\.[\w-]+)*\.(?:com|org|net|co\.uk|info|biz|io|uk)\b(?:/\S*)?', ' urltoken ', text)
    text = re.sub(r'\+?\d(?:[\s().-]*\d){6,}', ' phonetoken ', text)
    text = re.sub(r'\w*\d\w*', ' numbertoken ', text)
    return ' '.join(text.split())
