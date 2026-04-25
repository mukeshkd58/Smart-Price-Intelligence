"""Validate scraper.py parsers against fixture HTML that mirrors books.toscrape.com.

Runs without network access — exercises only the parsing functions.
"""
from bs4 import BeautifulSoup
from scraper import parse_listing_page, parse_detail_page, has_next_page


LISTING_HTML = """
<html><body>
<section><ol class="row">
  <li><article class="product_pod">
    <div class="image_container"><a href="a-light-in-the-attic_1000/index.html"><img/></a></div>
    <p class="star-rating Three"></p>
    <h3><a href="a-light-in-the-attic_1000/index.html" title="A Light in the Attic">A Light...</a></h3>
    <div class="product_price"><p class="price_color">£51.77</p></div>
  </article></li>
  <li><article class="product_pod">
    <h3><a href="tipping-the-velvet_999/index.html">Tipping the Velvet</a></h3>
  </article></li>
</ol></section>
<ul class="pager"><li class="next"><a href="page-2.html">next</a></li></ul>
</body></html>
"""

LISTING_HTML_LAST_PAGE = LISTING_HTML.replace(
    '<li class="next"><a href="page-2.html">next</a></li>', ""
)

DETAIL_HTML = """
<html><body>
<ul class="breadcrumb">
  <li><a href="../../../index.html">Home</a></li>
  <li><a href="../../books_1/index.html">Books</a></li>
  <li><a href="../../category/books/poetry_23/index.html">Poetry</a></li>
  <li class="active">A Light in the Attic</li>
</ul>
<article class="product_page">
  <div class="row product_main_block">
    <div class="product_main">
      <h1>A Light in the Attic</h1>
      <p class="price_color">£51.77</p>
      <p class="instock availability">In stock (22 available)</p>
      <p class="star-rating Three"><i class="icon-star"></i></p>
    </div>
  </div>
  <div id="product_description" class="sub-header"><h2>Product Description</h2></div>
  <p>It's hard to imagine a world without A Light in the Attic.</p>
  <table class="table table-striped">
    <tr><th>UPC</th><td>a897fe39b1053632</td></tr>
    <tr><th>Product Type</th><td>Books</td></tr>
    <tr><th>Price (excl. tax)</th><td>£51.77</td></tr>
    <tr><th>Price (incl. tax)</th><td>£51.77</td></tr>
    <tr><th>Tax</th><td>£0.00</td></tr>
    <tr><th>Availability</th><td>In stock (22 available)</td></tr>
    <tr><th>Number of reviews</th><td>0</td></tr>
  </table>
</article>
</body></html>
"""


def test_listing_page():
    soup = BeautifulSoup(LISTING_HTML, "html.parser")
    urls = list(parse_listing_page(soup))
    assert len(urls) == 2, f"expected 2 URLs, got {len(urls)}"
    assert urls[0].endswith("a-light-in-the-attic_1000/index.html")
    assert urls[0].startswith("https://books.toscrape.com/catalogue/")
    assert has_next_page(soup) is True
    print(f"  OK  parse_listing_page -> {len(urls)} URLs, has_next=True")


def test_listing_last_page():
    soup = BeautifulSoup(LISTING_HTML_LAST_PAGE, "html.parser")
    assert has_next_page(soup) is False
    print("  OK  has_next_page returns False on last page")


def test_detail_page():
    soup = BeautifulSoup(DETAIL_HTML, "html.parser")
    book = parse_detail_page(soup, "https://example/test")
    assert book is not None
    assert book.title == "A Light in the Attic", book.title
    assert book.price == 51.77, book.price
    assert book.rating == 3, book.rating
    assert book.availability == 22, book.availability
    assert book.num_reviews == 0, book.num_reviews
    assert book.category == "Poetry", book.category
    assert book.upc == "a897fe39b1053632", book.upc
    assert book.description and book.description.startswith("It's hard"), book.description
    print(f"  OK  parse_detail_page -> {book.title!r}, £{book.price}, "
          f"{book.rating}★, {book.availability} in stock, "
          f"{book.num_reviews} reviews, category={book.category!r}")


def test_detail_page_missing_fields():
    """Parser should not crash if optional fields are absent."""
    minimal = """
    <html><body><div class="product_main"><h1>Bare Book</h1></div></body></html>
    """
    soup = BeautifulSoup(minimal, "html.parser")
    book = parse_detail_page(soup, "https://example/bare")
    assert book is not None
    assert book.title == "Bare Book"
    assert book.price is None
    assert book.rating is None
    assert book.upc is None
    print("  OK  parse_detail_page handles missing optional fields")


if __name__ == "__main__":
    print("Running parser tests against fixture HTML...\n")
    test_listing_page()
    test_listing_last_page()
    test_detail_page()
    test_detail_page_missing_fields()
    print("\nAll tests passed.")
