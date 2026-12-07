
import re

def clean_text(text):
    # Convert text into lowercase
    text = str(text).lower()

    # Remove HTML tags
    text = re.sub(r'<[^>]+>', ' ', text)

    # Remove extra spaces and new lines
    text = re.sub(r'\s+', ' ', text)

    return text.strip()
