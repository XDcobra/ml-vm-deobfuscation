function isPrime(n) {
  if (n < 2) { return false; }
  for (var d = 2; d * d <= n; d++) { if (n % d === 0) { return false; } }
  return true;
}
var IN = [0,1,2,4,17,91,97,221,997,1001,7919,8633];
for (var k = 0; k < IN.length; k++) console.log(isPrime(IN[k]));
