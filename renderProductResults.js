/* renderProductResults.js -- detect & render Amazon product data in AI text
 * Requires CSS variables: --surface, --accent, --green, --text (dark theme)
 *
 * Usage: element.innerHTML = renderProductResults(renderMarkdown(text));
 */

function renderProductResults(html) {
  // 1. Amazon URLs -> "Shop on Amazon" buttons
  html = html.replace(
    /https?:\/\/(?:www\.)?amazon\.com\/(?:[^\s<"]*?\/)?(?:dp|gp\/product)\/([A-Z0-9]{10})[^\s<"]*/g,
    (url, asin) =>
      `<a class="pr-shop-btn" href="${url}" target="_blank" rel="noopener">` +
      `Shop on Amazon</a>`
  );

  // 2. Prices -> green styled spans
  html = html.replace(
    /(\$\d{1,6}(?:\.\d{2})?)(?!<\/span>)/g,
    '<span class="pr-price">$1</span>'
  );

  // 3. Star ratings -> visual stars (e.g. "4.5/5 stars" or "4.5 out of 5")
  html = html.replace(
    /(\d(?:\.\d)?)\s*(?:\/\s*5\s*stars?|out of 5\s*stars?|\/5\s*\u2605?|stars?\s*\((\d[\d,]*)\s*reviews?\))/gi,
    (_, rating, reviews) => {
      const r = parseFloat(rating);
      let stars = '';
      for (let i = 1; i <= 5; i++)
        stars += i <= r ? '\u2605' : i - 0.5 <= r ? '\u00BD' : '\u2606';
      const rev = reviews ? ` <span class="pr-reviews">(${reviews})</span>` : '';
      return `<span class="pr-stars" title="${r}/5">${stars} ${r}</span>${rev}`;
    }
  );

  // 4. Image URLs -> inline images (common CDN patterns)
  html = html.replace(
    /(?<!src=["'])(?<!<img[^>]*)(https?:\/\/[^\s<"]+\.(?:jpg|jpeg|png|webp))(?![^<]*<\/a>)/gi,
    '<img class="pr-img" src="$1" alt="product" loading="lazy">'
  );

  return html;
}
