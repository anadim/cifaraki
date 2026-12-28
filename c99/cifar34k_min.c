#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#define L(i,n) for(int i=0;i<(n);i++)
#define C(x) if(!(x))exit(1)
typedef float F;
unsigned char z[32870],I[3072];
signed char a[100774];
F w[97530],X[49152],Y[49152],Z[98304],*W;
int p=1028,m=676,T[19],E[19],S,D,N;
int J(void){C(p<32870);
return z[p++];
}
int R(int i){C(T[i]<E[i]);
return a[T[i]++];
}
F h(void){int i=m++,x=256*z[i]+z[i+176],e=x/1024%32;
C(e<31);
return ldexpf((x%1024+(e?1024:0))*(x<32768?1:-1),e?e-25:-24);
}
void t(int n,int k){F b=h(),d=h();
int s=17+R(2);
L(i,n){F f=b+d*R(s);
if(k){int g=k<0?3+R(0):7+R(1);
L(j,abs(k))*W++=f*R(g);
}
else*W++=f;
}
if(k)t(n,0);
}
void P(void){FILE*f=fopen("solver","rb");
C(f&&fread(z,1,32870,f)==32870&&getc(f)==EOF);
fclose(f);
int u=0,v=0,b[]={1152,426,88,5840,18224,42272,12000,3913,1820,931,3850,1512,637,1063,1367,740,375,1400,3164}
;
L(s,19){int k=s?s==1?10:s==2?2:s<7?11:s<17?15:64:4,c[65]={0}
;
L(j,k){c[j+1]=c[j]+256*z[u]+z[u+338];
u++;
}
C(c[k]==4096);
uint32_t x=0;
L(j,4)x=x*256+J();
T[s]=v;
E[s]=v+b[s];
while(v<E[s]){int r=x%4096,j=0;
while(c[j+1]<=r)j++;
a[v++]=j-(k%2?k/2:0);
x=x/4096*(c[j+1]-c[j])+r-c[j];
while(x<8388608)x=x*256+J();
}
C(x==8388608);
}
W=w;
for(int d=48;d<=80;d+=32){t(d,d==48?27:48);
t(d,0);
t(d,0);
L(i,3){L(j,3)t(d/4,j?49:9);
t(d,0);
t(d,0);
t(2*d,-d);
t(d,-d);
t(d,0);
}
}
t(10,80);
L(i,19){C(T[i]==E[i]);
}
}
void c(F*x,F*y,int K,int G,int k,int s,int d,int g){int f=K*k*k,l=S*s,p=(k-1)*d/2;
L(o,G){memset(y,0,N*sizeof(F));
L(j,f){F r=g?W[o*f+j]:1,*z=x+((g?o/g:o)*K+j/k/k)*l*l;
if(k==1){L(i,N)y[i]+=r*z[i];
}
else{L(i,S){int a=i*s+j/k%k*d-p;
if(a>=0&&a<l)L(u,S){int b=u*s+j%k*d-p;
if(b>=0&&b<l)y[i*S+u]+=r*z[l*a+b];
}
}
}
}
L(i,N)y[i]=g?y[i]+W[G*f+o]:y[i]/9;
y+=N;
}
if(g)W+=G*(f+1);
}
void M(F*x){L(i,N){F a=0,b=0;
L(j,D){a+=x[i+j*N];
}
a/=D;
L(j,D){F u=x[i+j*N]-a;
b+=u*u;
}
b=1/sqrtf(1e-5f+b/D);
L(j,D){int p=i+j*N;
x[p]=(x[p]-a)*b*W[j]+W[j+D];
}
}
W+=D*2;
}
int O(int x){return x<0?-x:x>31?62-x:x;
}
int main(int n,char**v){C(n==2||(n==3&&(!strcmp(v[1],"--1view")||!strcmp(v[1],"--10view"))));
P();
FILE*f=fopen(v[n-1],"rb"),*l=NULL;
C(f&&!fseek(f,0,SEEK_END));
long z=ftell(f),H=0;
int B=z==31035526,k=z%3073?3072:3073;
C(z>0&&(B||z%k==0));
rewind(f);
if(B){l=fopen(v[n-1],"rb");
C(l&&!fseek(l,59,SEEK_SET)&&!fseek(f,20217,SEEK_SET));
}
else if(k==3073)l=f;
z=B?10000:z/k;
L(q,z){int A=0;
if(B){do A=getc(l);
while(A=='e'||A=='(');
C(A=='K');
}
if(l){A=getc(l);
C(A>=0&&A<10);
}
C(fread(I,1,3072,f)==3072);
F b[10]={0}
;
L(r,n==3&&v[1][3]=='v'?1:10){int a=r/2,u[]={125,123,114}
,e[]={63,62,67}
;
L(i,1024){int p=O(i/32+(a?a<3?-1:1:0))*32+O((r%2?31-i%32:i%32)+(a?a%2?-1:1:0));
L(j,3)Y[j*1024+i]=(F)(I[l?j*1024+p:p*3+j]-u[j])/e[j];
}
W=w;
L(l,2){D=l?80:48;
S=32>>l;
N=S*S;
F*x=l?Y:X,*y=l?X:Y;
c(y,x,3,D,3+l,1+l,1,l?5:48);
M(x);
int q=D/4,h=q*N;
L(a,3){memcpy(y,x,h*sizeof(F));
c(x+h,y+h,1,q,3,1,1,1);
c(x+2*h,y+2*h,1,q,7,1,1,1);
c(x+3*h,Z,1,q,3,1,1,0);
c(Z,y+3*h,1,q,7,1,3,1);
M(y);
c(y,Z,D,2*D,1,1,1,2*D);
L(i,N*D){F z=Z[i];
Z[i]=z*tanhf(expf(z<4?z:4))*Z[N*D+i];
}
c(Z,y,D,D,1,1,1,D);
L(i,N*D){x[i]=y[i]+x[i]*W[i/N];
}
W+=D;
}
}
L(i,80){double s=0;
L(j,256){s+=Y[i*256+j];
}
X[i]=s/256;
}
S=N=1;
c(X,Y,80,10,1,1,1,10);
L(i,10)b[i]+=(r<2?2:1)*Y[i];
}
int j=0;
L(i,10){if(b[i]>b[j])j=i;
}
if(l)H+=j==A;
else printf("%d\n",j);
}
if(l)printf("%ld/%ld (%.2f%%)\n",H,z,100.*H/z);
return ferror(f)||fflush(stdout);
}

