package g2p

import (
	"strconv"
	"strings"
)

// English number names as num2words (lang "en", the library misaki uses)
// spells them: cardinal, ordinal, year and decimal forms. Only the words
// matter to the G2P (misaki splits on non-letters and drops "and"), so
// the separators are spaces and hyphens as num2words prints them.

var (
	ones = []string{"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
		"ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"}
	tens   = []string{"", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"}
	scales = []string{"", "thousand", "million", "billion", "trillion", "quadrillion", "quintillion"}
)

func under1000(n int) string {
	var parts []string
	if n >= 100 {
		parts = append(parts, ones[n/100], "hundred")
		n %= 100
		if n > 0 {
			parts = append(parts, "and")
		}
	}
	if n >= 20 {
		t := tens[n/10]
		if n%10 != 0 {
			t += "-" + ones[n%10]
		}
		parts = append(parts, t)
	} else if n > 0 || len(parts) == 0 {
		parts = append(parts, ones[n])
	}
	return strings.Join(parts, " ")
}

// cardinal spells an integer ("one thousand, two hundred and three").
func cardinal(n int64) string {
	if n < 0 {
		return "minus " + cardinal(-n)
	}
	if n < 1000 {
		return under1000(int(n))
	}
	var groups []int
	for v := n; v > 0; v /= 1000 {
		groups = append(groups, int(v%1000))
	}
	var parts []string
	for i := len(groups) - 1; i >= 0; i-- {
		g := groups[i]
		if g == 0 {
			continue
		}
		s := under1000(g)
		if i > 0 {
			if i >= len(scales) {
				return strconv.FormatInt(n, 10)
			}
			s += " " + scales[i]
		} else if g < 100 {
			s = "and " + s
		}
		parts = append(parts, s)
	}
	out := parts[0]
	for _, p := range parts[1:] {
		if strings.HasPrefix(p, "and ") {
			out += " " + p
		} else {
			out += ", " + p
		}
	}
	return out
}

// ordinal spells an integer as an ordinal ("twenty-first").
func ordinal(n int64) string {
	c := cardinal(n)
	cut := strings.LastIndexAny(c, " -")
	head, last := c[:cut+1], c[cut+1:]
	switch last {
	case "one":
		last = "first"
	case "two":
		last = "second"
	case "three":
		last = "third"
	case "five":
		last = "fifth"
	case "eight":
		last = "eighth"
	case "nine":
		last = "ninth"
	case "twelve":
		last = "twelfth"
	default:
		if strings.HasSuffix(last, "y") {
			last = last[:len(last)-1] + "ieth"
		} else {
			last += "th"
		}
	}
	return head + last
}

// year spells a year as num2words' to_year ("nineteen ninety", "twenty
// ten", "two thousand and five", "nineteen oh-five").
func year(n int64) string {
	if n < 0 {
		return year(-n) + " BC"
	}
	high, low := n/100, n%100
	if high == 0 || (high%10 == 0 && low < 10) || high >= 100 {
		return cardinal(n)
	}
	h := cardinal(high)
	switch {
	case low == 0:
		return h + " hundred"
	case low < 10:
		return h + " oh-" + cardinal(low)
	}
	return h + " " + cardinal(low)
}

// decimal spells a decimal number given as text ("3.14" → "three point one
// four"), as num2words(float(text)) does for short decimals.
func decimal(s string) string {
	ip, fp, _ := strings.Cut(s, ".")
	fp = strings.TrimRight(fp, "0")
	n, _ := strconv.ParseInt(ip, 10, 64)
	out := cardinal(n)
	if strings.HasPrefix(ip, "-") && n == 0 {
		out = "minus " + out
	}
	if fp == "" {
		fp = "0"
	}
	out += " point"
	for _, c := range fp {
		out += " " + ones[c-'0']
	}
	return out
}
