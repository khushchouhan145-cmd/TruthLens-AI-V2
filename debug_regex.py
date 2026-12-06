import re

# Test the number_with_unit pattern
pattern = re.compile(
    r'\b\d{1,3}(?:,\d{3})*(?:\.\d+)?\s*(?:%|percent|°[CF]|celsius|fahrenheit|'
    r'km|m|cm|mm|kg|g|mg|lb|oz|ton|tonne|'
    r'million|billion|trillion|thousand|hundred|'
    r'USD|EUR|GBP|INR|JPY|CNY|\$|€|£|₹|¥)\b',
    re.IGNORECASE
)

# The actual test input
text = 'Apple Inc. paid $10 billion on 4 December 2026.'
print('Text:', repr(text))

matches = list(pattern.finditer(text))
for m in matches:
    print('Match:', m.group(), 'at', m.span())

# Also test the currency pattern
currency_pattern = re.compile(
    r'(?:USD|EUR|GBP|INR|JPY|CNY|\$|€|£|₹|¥)\s*\d{1,3}(?:,\d{3})*(?:\.\d{2})?\b'
    r'|\b\d{1,3}(?:,\d{3})*(?:\.\d{2})?\s*(?:USD|EUR|GBP|INR|JPY|CNY|\$|€|£|₹|¥)\b',
    re.IGNORECASE
)
matches2 = list(currency_pattern.finditer(text))
for m in matches2:
    print('Currency Match:', m.group(), 'at', m.span())