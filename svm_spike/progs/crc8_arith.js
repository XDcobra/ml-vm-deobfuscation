function crc8Arith(n) {
  if (n < 0) { n = -n; }
  var crc = 0;
  while (n > 0) {
    var digit = n % 10; var xA = crc; var xB = digit; var xR = 0; var xP = 1;
    for (var xi = 0; xi < 8; xi++) {
      var aB = xA % 2; var bB = xB % 2;
      if (aB !== bB) { xR = xR + xP; }
      xA = (xA - xA % 2) / 2; xB = (xB - xB % 2) / 2; xP = xP * 2;
    }
    crc = xR;
    var highBit = ((crc - crc % 128) / 128) % 2;
    crc = ((crc * 2) % 256) + highBit;
    n = (n - n % 10) / 10;
  }
  return crc;
}
var IN = [0,1,2,3,4,5,6,7,8,9,10,-5];
for (var k = 0; k < IN.length; k++) console.log(crc8Arith(IN[k]));
