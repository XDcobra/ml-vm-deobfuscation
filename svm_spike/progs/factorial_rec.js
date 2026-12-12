function factorialRec(n) {
  if (n <= 1) { return 1; }
  return n * factorialRec(n - 1);
}
var IN = [0,1,2,3,4,6,8,9,11,13,16,18];
for (var k = 0; k < IN.length; k++) console.log(factorialRec(IN[k]));
