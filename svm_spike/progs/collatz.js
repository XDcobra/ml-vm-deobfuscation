function collatzLength(n) {
  var steps = 0;
  while (n > 1) {
    if (n % 2 === 0) { n = (n - n % 2) / 2; } else { n = 3 * n + 1; }
    steps++;
  }
  return steps;
}
var IN = [0,1,2,3,6,7,9,12,16,19,25,64];
for (var k = 0; k < IN.length; k++) console.log(collatzLength(IN[k]));
