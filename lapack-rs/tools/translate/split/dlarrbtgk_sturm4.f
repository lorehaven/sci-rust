      SUBROUTINE DLARRBTGK_STURM4( N, D, LLD, NB, X, CNT )
*
*     Evaluate one to four independent Sturm counts while preserving the
*     scalar operation order of each recurrence.  Interleaving exposes the
*     otherwise serial floating-point divisions to an out-of-order CPU.
*
      INTEGER            N, NB, CNT( * )
      DOUBLE PRECISION   D( * ), LLD( * ), X( * )
      INTEGER            C1, C2, C3, C4, J
      DOUBLE PRECISION   DP1, DP2, DP3, DP4, S1, S2, S3, S4
*
      C1 = 0
      S1 = -X( 1 )
      IF( NB.EQ.1 ) THEN
         DO 10 J = 1, N - 1
            DP1 = D( J ) + S1
            S1 = S1*LLD( J ) / DP1 - X( 1 )
            IF( DP1.LT.0.0D0 ) C1 = C1 + 1
   10    CONTINUE
         DP1 = D( N ) + S1
         IF( DP1.LT.0.0D0 ) C1 = C1 + 1
         CNT( 1 ) = C1
      ELSE IF( NB.EQ.2 ) THEN
         C2 = 0
         S2 = -X( 2 )
         DO 20 J = 1, N - 1
            DP1 = D( J ) + S1
            DP2 = D( J ) + S2
            S1 = S1*LLD( J ) / DP1 - X( 1 )
            S2 = S2*LLD( J ) / DP2 - X( 2 )
            IF( DP1.LT.0.0D0 ) C1 = C1 + 1
            IF( DP2.LT.0.0D0 ) C2 = C2 + 1
   20    CONTINUE
         DP1 = D( N ) + S1
         DP2 = D( N ) + S2
         IF( DP1.LT.0.0D0 ) C1 = C1 + 1
         IF( DP2.LT.0.0D0 ) C2 = C2 + 1
         CNT( 1 ) = C1
         CNT( 2 ) = C2
      ELSE IF( NB.EQ.3 ) THEN
         C2 = 0
         C3 = 0
         S2 = -X( 2 )
         S3 = -X( 3 )
         DO 30 J = 1, N - 1
            DP1 = D( J ) + S1
            DP2 = D( J ) + S2
            DP3 = D( J ) + S3
            S1 = S1*LLD( J ) / DP1 - X( 1 )
            S2 = S2*LLD( J ) / DP2 - X( 2 )
            S3 = S3*LLD( J ) / DP3 - X( 3 )
            IF( DP1.LT.0.0D0 ) C1 = C1 + 1
            IF( DP2.LT.0.0D0 ) C2 = C2 + 1
            IF( DP3.LT.0.0D0 ) C3 = C3 + 1
   30    CONTINUE
         DP1 = D( N ) + S1
         DP2 = D( N ) + S2
         DP3 = D( N ) + S3
         IF( DP1.LT.0.0D0 ) C1 = C1 + 1
         IF( DP2.LT.0.0D0 ) C2 = C2 + 1
         IF( DP3.LT.0.0D0 ) C3 = C3 + 1
         CNT( 1 ) = C1
         CNT( 2 ) = C2
         CNT( 3 ) = C3
      ELSE
         C2 = 0
         C3 = 0
         C4 = 0
         S2 = -X( 2 )
         S3 = -X( 3 )
         S4 = -X( 4 )
         DO 40 J = 1, N - 1
            DP1 = D( J ) + S1
            DP2 = D( J ) + S2
            DP3 = D( J ) + S3
            DP4 = D( J ) + S4
            S1 = S1*LLD( J ) / DP1 - X( 1 )
            S2 = S2*LLD( J ) / DP2 - X( 2 )
            S3 = S3*LLD( J ) / DP3 - X( 3 )
            S4 = S4*LLD( J ) / DP4 - X( 4 )
            IF( DP1.LT.0.0D0 ) C1 = C1 + 1
            IF( DP2.LT.0.0D0 ) C2 = C2 + 1
            IF( DP3.LT.0.0D0 ) C3 = C3 + 1
            IF( DP4.LT.0.0D0 ) C4 = C4 + 1
   40    CONTINUE
         DP1 = D( N ) + S1
         DP2 = D( N ) + S2
         DP3 = D( N ) + S3
         DP4 = D( N ) + S4
         IF( DP1.LT.0.0D0 ) C1 = C1 + 1
         IF( DP2.LT.0.0D0 ) C2 = C2 + 1
         IF( DP3.LT.0.0D0 ) C3 = C3 + 1
         IF( DP4.LT.0.0D0 ) C4 = C4 + 1
         CNT( 1 ) = C1
         CNT( 2 ) = C2
         CNT( 3 ) = C3
         CNT( 4 ) = C4
      END IF
*
*     Match the original guarded recurrence exactly if a fast recurrence
*     produced NaN.  This path is exceptional; the normal path above is
*     the performance target.
*
      IF( .NOT.( S1.GT.0.0D0 .OR. S1.LT.1.0D0 ) )
     $   CALL DLARRBTGK_STURM_SLOW( N, D, LLD, X( 1 ), CNT( 1 ) )
      IF( NB.GE.2 ) THEN
         IF( .NOT.( S2.GT.0.0D0 .OR. S2.LT.1.0D0 ) )
     $      CALL DLARRBTGK_STURM_SLOW( N, D, LLD, X( 2 ), CNT( 2 ) )
      END IF
      IF( NB.GE.3 ) THEN
         IF( .NOT.( S3.GT.0.0D0 .OR. S3.LT.1.0D0 ) )
     $      CALL DLARRBTGK_STURM_SLOW( N, D, LLD, X( 3 ), CNT( 3 ) )
      END IF
      IF( NB.GE.4 ) THEN
         IF( .NOT.( S4.GT.0.0D0 .OR. S4.LT.1.0D0 ) )
     $      CALL DLARRBTGK_STURM_SLOW( N, D, LLD, X( 4 ), CNT( 4 ) )
      END IF
      RETURN
      END
