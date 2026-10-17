from bs4 import BeautifulSoup

def read_html_content(html):
    soup = BeautifulSoup(html, "html.parser")

    for element in soup(["script", "style", "noscript"]):
        element.decompose()

    text = " ".join(soup.stripped_strings)

    return {
        "text_chars": len(text),
        "table_count": len(soup.find_all("table")),
        "image_count": len(soup.find_all("img")),
    }