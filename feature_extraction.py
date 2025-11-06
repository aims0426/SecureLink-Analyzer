# feature_extraction.py
import re
import math
from urllib.parse import urlparse
from collections import Counter

# ===========================================
# Helper Functions
# ===========================================

def shannon_entropy(s):
    """Measures randomness of characters in a string."""
    if not s:
        return 0
    counts = Counter(s)
    probs = [c / len(s) for c in counts.values()]
    return -sum(p * math.log2(p) for p in probs)

def is_ip(domain):
    """Checks if the domain is an IP address."""
    return bool(re.match(r'^\d{1,3}(\.\d{1,3}){3}$', domain))

def get_tld_info(url):
    """Extracts TLD (like .com, .in) and public suffix (like example.com)."""
    try:
        if not url.startswith(("http://", "https://")):
            url = "http://" + url
        netloc = urlparse(url).netloc.lower().split(':')[0]
        if netloc.startswith("www."):
            netloc = netloc[4:]
        parts = netloc.split('.')
        if len(parts) >= 2:
            root_tld = parts[-1]
            public_suffix = ".".join(parts[-2:])
        else:
            root_tld = parts[-1] if parts else ''
            public_suffix = netloc
    except Exception:
        root_tld, public_suffix = '', ''
    return root_tld, public_suffix

# Risk scores for certain TLDs
risky_tlds = {
    'xyz': 0.9, 'top': 0.85, 'pw': 0.8, 'icu': 0.8, 'men': 0.75,
    'loan': 0.8, 'click': 0.8, 'info': 0.6, 'biz': 0.6, 'win': 0.7
}
safe_tlds = {'com','org','net','edu','gov','co','uk','in','ae','us','ca','de','fr','jp','cn'}

def tld_risk_score_from_tld(tld):
    """Assigns a risk score to a TLD."""
    if not tld:
        return 0.0
    tld = tld.lower().strip()
    if tld in risky_tlds:
        return risky_tlds[tld]
    if tld in safe_tlds:
        return 0.0
    return 0.2


# ===========================================
# Main Feature Extraction
# ===========================================
def extract_features(url):
    """
    Extracts all lexical + structural features from a URL.
    Must match the training features used in the model.
    """
    feats = {}
    try:
        # Ensure URL has scheme
        if not url.startswith(("http://", "https://")):
            url = "http://" + url

        parsed = urlparse(url)
        domain = parsed.netloc
        path = parsed.path or ""
        query = parsed.query or ""

        # ---- Lexical & Structural Features ----
        feats['url_length'] = len(url)
        feats['domain_length'] = len(domain)
        feats['path_length'] = len(path)
        feats['query_length'] = len(query)
        feats['num_dots'] = url.count('.')
        feats['num_hyphens'] = url.count('-')
        feats['num_underscores'] = url.count('_')
        feats['num_digits'] = sum(c.isdigit() for c in url)
        feats['num_special_chars'] = sum(not c.isalnum() for c in url)
        feats['has_https'] = int(url.startswith('https'))
        feats['is_ip'] = int(is_ip(domain))
        feats['num_subdomains'] = domain.count('.') - 1
        feats['entropy'] = shannon_entropy(url)
        feats['num_params'] = url.count('=')

        # ---- Keyword-based Features ----
        suspicious_keywords = [
            'login','update','secure','account','bank',
            'verify','password','signin'
        ]
        feats['num_suspicious_words'] = sum(1 for w in suspicious_keywords if w in url.lower())

        # ---- TLD Features ----
        root_tld, public_suffix = get_tld_info(url)
        feats['tld'] = root_tld
        feats['public_suffix'] = public_suffix
        feats['is_country_tld'] = int(len(root_tld) == 2)
        feats['tld_risk_score'] = tld_risk_score_from_tld(root_tld)

    except Exception:
        # fallback with zeros
        feats = {k: 0 for k in [
            'url_length','domain_length','path_length','query_length',
            'num_dots','num_hyphens','num_underscores','num_digits',
            'num_special_chars','has_https','is_ip','num_subdomains',
            'entropy','num_params','num_suspicious_words','tld',
            'public_suffix','is_country_tld','tld_risk_score'
        ]}

    return feats
