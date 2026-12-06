import re

# Test the updated patterns from the module
from core.nlp.preprocessing import TextPreprocessor

preprocessor = TextPreprocessor()

text = 'Apple Inc. paid $10 billion on 4 December 2026.'
print('Text:', repr(text))

entities = preprocessor.extract_entities(text)
print('Numbers:', entities['numbers'])
print('Currency:', entities['currency'])
print('Dates:', entities['dates'])
print('Quoted:', entities['quoted_text'])
print('Hyphenated:', entities['hyphenated_terms'])

# Check if $10 billion is in numbers
has_dollar_10_billion = any('$10 billion' in n for n in entities['numbers'])
print('Has $10 billion in numbers:', has_dollar_10_billion)