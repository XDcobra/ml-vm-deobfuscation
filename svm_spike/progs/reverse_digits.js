function reverseDigits(n) {
  if (n < 0) { n = -n; }
  var rev = 0;
  while (n > 0) { rev = rev * 10 + n % 10; n = (n - n % 10) / 10; }
  return rev;
}
var IN = [0,1,10,12,123,1000,9999,-42,12345,100200,987654321,1000000001];
for (var k = 0; k < IN.length; k++) console.log(reverseDigits(IN[k]));
