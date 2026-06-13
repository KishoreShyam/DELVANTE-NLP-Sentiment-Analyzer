import re

def clean_text(text):
    """
    Cleans raw review/tweet text by removing noise like HTML tags, 
    URLs, mentions, special characters, and extra whitespaces.
    """
    if not isinstance(text, str):
        return ""
    
    # 1. Lowercase the text
    text = text.lower()
    
    # 2. Remove HTML tags (e.g., <br />, &amp;, etc.)
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'&[a-z0-9#]+;', ' ', text)
    
    # 3. Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    
    # 4. Remove Twitter mentions (e.g., @user)
    text = re.sub(r'@\w+', ' ', text)
    
    # 5. Handle hashtags: remove '#' symbol but keep the word
    text = re.sub(r'#(\w+)', r'\1', text)
    
    # 6. Remove numbers and special characters/punctuation
    # We keep letters and basic spaces.
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    
    # 7. Remove extra whitespaces
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text
