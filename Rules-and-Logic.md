Underlying rule for snippet tagging is quite simple. In simple terms, the rule is to find some predetermined keywords in snippet header text. These predetermined keywords have been identified and collected through observation, research and data analysis. As discussed on Home page, our goal is to tag a given snippet on various parameters like `snippet type`, `activity type`, `place type`, etc. For this purpose, the keywords are categorised into all of these parameters, so that to tag a snippet for `activity type` we will try to find the `activity type` keywords in snippet header text, and so on. These keywords are stored in a central repository and can be accessed using web APIs. New keywords can be added to the repository at times. 

As already said, the rule is to find the keywords in snippet header text. To tag a snippet for a parameter, we will take all the keywords for that parameter and do exact string matching over words in snippet header text, one keyword at a time. When a keyword exactly matches with a word, we will consider that snippet tagged for that parameter and parameter value being the matched keyword. But given the complexity of natural _English_ language, by doing just simple string matching we will miss out lots of valid cases. What if a keyword is ```hike``` and snippet header has a word ```hiking```. What if a keyword is ```sea beach``` and snippet heading is ```Arabian sea and its beaches```. They both are __valid__ match cases for us. And then there is casing (lower and upper) to be considered. So, we need to re-strategize our string matching approach to tackle these situations. The idea is to pre-process the keywords and header texts before doing the match. Read on to find out how we do the pre-processing.

* __Pre-processing of header text__: Following are the steps involved in the pre-processing of header text  
  1. _Lower-casing_: Convert header text to lower case.
  2. _Tokenization_: Break the header text into list of words.
  3. _Lemmatisation and Stemming_: Create a exhaustive list that contains all the [lemmas](https://en.wikipedia.org/wiki/Lemmatisation) and [stems](https://en.wikipedia.org/wiki/Stemming) of all the words, including words themselves, from #2 above.

_Example_: If the header text is `'Top romantic destinations near Kerala'`, it will result into the list: `['top', 'romantic', 'destinations', 'destination', 'near', 'kerala']`.

_Sample code_
```python
from nltk import word_tokenize
from nltk.stem.porter import PorterStemmer
from nltk.stem.snowball import SnowballStemmer
from nltk.stem.wordnet import WordNetLemmatizer

def get_tokenized_header(header_text):  # To tokenize the header text
    return word_tokenize(str(header_text).lower())

def lemma(word):  # Lemmatization and Stemming of word
    porter = PorterStemmer()
    snowball = SnowballStemmer("english")
    wordnet = WordNetLemmatizer()
    
    ls = [porter.stem(word),snowball.stem(word),wordnet.lemmatize(word)]
    
    curr_set = set(ls)
    
    ls = list(curr_set)
    for w in ls:
        if w == word:
            ls.remove(w)
    return ls

def get_word_forms(word):  # To get all the lemma and stems of a word including word itself
    forms = [word]
    root_words = lemma(word)
    for root_word in root_words:
        if root_word:
            forms.append(root_word)
    return forms

def pre_process_header_text(header_text):
    header_words = []
    for word in get_tokenized_header(header_text):
        header_words += get_word_forms(word)
```

* __Pre-processing of a keyword__: A keyword can have a single word or multiple words. We follow the convention that multi-word keywords should be `-(hyphen)` separated. Following are the steps involved in the pre-processing of a keyword
  1. _Lower-casing_: Remove leading and trailing white spaces from the keyword and convert it to lower case.
  2. _Single or multi-word_: Identify whether keyword has single or multiple words by the presence of `-(hyphen)` in it.
      - _Single word_: If it is a single word keyword, create a list containing the keyword and all its lemmas and stems.
      - _Multi-word_: If it is a multi-word keyword, we will take the last word and find all the lemmas and stems of the last word. Then we will create a list of all the keywords by joining the non-last words of original multi-word keyword and lemmas and stems of last word, one at a time. In the resulting list we will also keep lists of words present in newly formed keywords for reasons mentioned further in this documentation. To achieve this, split the keyword at `-(hyphens)` resulting into a list of words. Pop the last word out of this list and let's call the popped word as `W` and the list without the last word as `L1`. Now, create a list `L2` containing `W` and all its lemmas and stems. For each word `i` in `L2`, create a list `L3` by adding `i` to the end of `L1`. i.e `L3 = L1 + [i]`. Join the words in `L3` and append it to the final resultant list `L`. Also append `L3` to `L`.

_Example_: If the keyword is `'Hiking'`, it will result into the list: `['hiking', 'hike']`. If the keyword is `'sky-diving'`, it will result into the list: `['skydiving', ['sky', 'diving'], 'skydive', ['sky', 'dive']]`.

> Steps mentioned above is for pre-processing of a single keyword. But we need to pre-process all the keywords of a particular category before we can use it for snippet tagging. To store all the pre-processed keywords we can use `dictionary` data structure like this:

```python
{
    "original_keyword_1": ['list', 'of', 'pre', 'processed', 'keywords'],
    "original_keyword_2": ['list', 'of', ['pre', 'processed'], 'keywords']
}
```

_Sample Code_
```python
def pre_process_keywords(keywords):
    words = {}

    for k in keywords:
        word = str(k).strip().lower()
        if '-' in word:
            parts = word.split("-")
            last_part_forms = get_word_forms(parts.pop())  # Method definition provided in above section.
            words[word] = []

            for form in last_part_forms:
                new_parts = parts + [form]
                words[word].append("".join(new_parts))
                words[word].append(new_parts)

        else:
            words[word] = get_word_forms(word)  # Method definition provided in above section.

    return words
```

---

After pre-processing of keywords and header text next step is snippet tagging on various parameters. Now is the time to define what we consider as a successful tag.

__How do we tag and rules that define a successful tag:__

As already discussed, in order to tag a snippet on a particular parameter, we first pre-process the header text of the snippet and keywords for that parameter. Remember that pre-processing the keywords will result into a dictionary with keys as original keywords and values as a list of words. And pre-processing of header text will also result into a list of words. For tagging, we will convert the list of words resulting from the pre-processing of header text into a set, say `S1`. Then for each key-value pair in the dictionary (resulting from pre-processing of keywords), if the key is a single word keyword, we will convert the value list into a set, say `S2`, and take the intersection of `S1` and `S2`. If intersection results anything then snippet is considered as tagged for that parameter with parameter value being the dictionary key. If the key is a multi-word keyword, then, as mentioned, the value list, say `L`, contains strings as well as lists. Now, we will iterate over every item `i` in `L`. If `i` is a string then we will check if `i` is present in `S1`. If present, then the snippet is considered as tagged for that parameter and parameter value being the key. If `i` is a list then convert the list into a set `S3` and take intersection of `S1` and `S3`. If resulting set from this intersection operation has length equal to the length of `S3` i.e. all words in keyword is present in header text irrespective of the order, then the snippet is considered as tagged.

_Example_: Let us say, the pre-processed header text of a snippet is `['beaches', 'beach', 'you', 'must', 'visit', 'when', 'you', 'are', 'in', 'goa']` and sample pre-processed keywords for tagging the snippet on a certain parameter is 
```python
D = {
  "beaches": ["beach", "beaches"],
  "scuba-diving": ["scubadiving", ["scuba", "diving"], "scubadive", ["scuba", "dive"]]
}
```
For tagging we will convert the pre-processed header text list into a set.
```python
S1 = set(['beaches', 'beach', 'you', 'must', 'visit', 'when', 'you', 'are', 'in', 'goa'])
```
Then we will iterate over key-value pair in above dictionary D and apply all the rules as follows:
```python
for key, val in D.items():
    if '-' not in key:  # single word keyword
        S2 = set(val)  # convert value list into set
        if S1 & S2:  # intersection of S1 and S2
            print("snippet tagged successfully.")
    else:  # multi-word keyword
        for item in val:  # iterate over items in val list
            if type(item) is str:  # item is string, check for presence
                if item in S1:
                    print("snippet tagged successfully.")
            else:  # item is list
                S2 = set(item)
                if len(S1 & S2) == len(S2):  # all words in keyword present in header
                    print("snippet tagged successfully.")
```

Before we move further, it is important to understand the html layout of a blog page. A blog page has a main header with ```h1``` html tag. Then, there are multiple snippets in the blog with each snippet having its own header text with ```h2``` html tag. On some occasions, snippets in a blog are grouped into few groups. In such cases, groups have a header text with ```h2``` html tag and snippets have a header text with ```h3``` html tag. Now we will move on to lay out rules for snippet tagging on various parameters.

* __Subject Tagging__: Every blog has a subject around which it is written and these subjects are categorised into various types like, `Things To Do`, `Places To Visit`, `Travelogue`, etc. And every snippet of a blog inherently has the same subject type as the blog, just that we call the snippet subject type as `snippet_type`. As mentioned on Home page, we are currently targeting blogs with only `Places To Visit`, `Things To Do` and `Accommodation` subject type. We have list of keywords for each of these subject categories. We also have a second priority list of keywords for `Places To Visit` and `Things To Do` category. For subject tagging, we will first pre-process the first and second priority keywords for `Places To Visit`, `Things To Do` and `Accommodation` categories and header text for `h1`, `h2` and `h3`(if present) tags for the snippet. Now, logic goes as follows:
    - _If `h3` tag is present_: First try to tag with `h1` header text and any of the first priority keywords. If tagging is not successful then try to tag with `h2` header text with same category of first priority keywords. If unsuccessful, then pick other two category keywords one by one and follow the same order. If tagging is still unsuccessful, then go for second priority keywords in the same manner.
    - _If `h3` tag is not present_: Then follow the same step as above with `h1` header text only.

* __Place Type Tagging__: For place type tagging, pre-process the keywords for place type category and `h1`, `h2` and `h3` header text. First try to tag with the `h1` header text, then with `h2` and finally with `h3` header text.

* __Activity Type, Month, Season, Occasion, Budget, Theme, Time of Day and With Whom Tagging__: Same as above except that we use keywords for respective category.


* __Location Tagging__: